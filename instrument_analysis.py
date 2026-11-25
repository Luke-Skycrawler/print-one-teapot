"""acoustic tests of the assembled bottle
this measures a forced response
"""
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import time
import numpy as np
from helmholtz_bem import HelmholtzBEM,TriangleMesh


@dataclass
class InstrumentCase:
    state: str
    mesh: TriangleMesh
    drive_faces: np.ndarray
    receivers: np.ndarray
    variant: str = 'three_piece'
    mesh_path: str = ''


@dataclass
class FieldResult:
    frequency: float
    pressure: np.ndarray
    response: float
    residual: float
    seconds: float
    device: str


@dataclass
class SweepResult:
    state: str
    fields: list
    peak: FieldResult | None
    integration_change: float | None
    cancelled: bool = False
    variant: str = 'three_piece'


def load_case(root,state='open',variant='three_piece'):
    if state not in ('open','covered'):
        raise ValueError('Finger hole must be open or covered')
    root=Path(root)
    manifests={'three_piece':'instrument.json','one_piece':'instrument_one_piece.json'}
    if variant not in manifests:raise ValueError('Unknown mouthpiece variant')
    manifest=json.loads((root/'models'/manifests[variant]).read_text())
    data=manifest['cases'][state]
    mesh=TriangleMesh.from_obj(root/'models'/data['mesh'])
    drive=np.asarray(data['drive_faces'],dtype=int)
    if not len(drive) or drive.min()<0 or drive.max()>=len(mesh.faces):
        raise ValueError('Invalid instrument source patch')
    if not np.allclose(mesh.centroids[drive,2],4,atol=1e-6):
        raise ValueError('Instrument mesh does not match its source patch')
    return InstrumentCase(state,mesh,drive,np.asarray(manifest['receiver_points_mm'],float),variant,data['mesh'])


def solve_at(case,frequency,device=None,quadrature_order=16):
    if not np.isfinite(frequency) or frequency<=0:
        raise ValueError('Frequency must be positive')
    start=time.perf_counter()
    k=2*np.pi*frequency*.001/343
    solver=HelmholtzBEM(case.mesh,k,domain='exterior',device=device,
                       quadrature_order=quadrature_order,singular_order=48)
    q=np.zeros(len(case.mesh.faces),complex)
    # q = i*k*v in relative units (rho*c=1). Fix integrated piston velocity
    # across frequency and mesh changes, rather than fixing one triangle's q.
    q[case.drive_faces]=1j*k/case.mesh.areas[case.drive_faces].sum()
    solution=solver.solve_neumann(q)
    receivers=solution.evaluate(case.receivers)
    response=float(np.sqrt(np.mean(np.abs(receivers)**2)))
    if not np.isfinite(solution.u).all() or not np.isfinite(response):
        raise ValueError('Non-finite instrument response')
    return FieldResult(float(frequency),solution.u.copy(),response,
                       solution.relative_residual,time.perf_counter()-start,str(solver.device))


def sweep(case,start,stop,steps=29,device=None,quadrature_order=16,
          progress=None,cancelled=lambda:False,refine=True,check_accuracy=True):
    if not np.isfinite([start,stop]).all() or not 0<start<stop:
        raise ValueError('Sweep requires 0 < start < stop')
    if not isinstance(steps,(int,np.integer)) or not 3<=steps<=201:
        raise ValueError('Choose between 3 and 201 sweep samples')
    samples={}

    def sample(f):
        if cancelled():
            raise InterruptedError()
        key=float(f)
        if key not in samples:
            samples[key]=solve_at(case,key,device,quadrature_order)
            if progress:
                progress(case.state,samples[key])
        if cancelled():
            raise InterruptedError()
        return samples[key]

    peak=None
    change=None
    try:
        coarse=[sample(f) for f in np.linspace(start,stop,steps)]
        candidates=[i for i in range(1,len(coarse)-1)
                    if coarse[i].response>coarse[i-1].response
                    and coarse[i].response>coarse[i+1].response]
        if candidates:
            best=max(candidates,key=lambda i:coarse[i].response)
            peak=coarse[best]
            if refine:
                low,high=coarse[best-1].frequency,coarse[best+1].frequency
                phi=(np.sqrt(5)-1)/2
                left=high-phi*(high-low);right=low+phi*(high-low)
                fl,fr=sample(left),sample(right)
                for _ in range(13):
                    if fl.response>fr.response:
                        high,right,fr=right,left,fl
                        left=high-phi*(high-low);fl=sample(left)
                    else:
                        low,left,fl=left,right,fr
                        right=low+phi*(high-low);fr=sample(right)
                peak=max(samples.values(),key=lambda field:field.response)
            if check_accuracy:
                if cancelled():
                    raise InterruptedError()
                reference=solve_at(case,peak.frequency,device,2*quadrature_order)
                weights=case.mesh.areas
                change=float(np.sqrt(np.sum(weights*np.abs(peak.pressure-reference.pressure)**2)
                                    /max(np.sum(weights*np.abs(reference.pressure)**2),1e-30)))
        return SweepResult(case.state,sorted(samples.values(),key=lambda s:s.frequency),peak,change,variant=case.variant)
    except InterruptedError:
        return SweepResult(case.state,sorted(samples.values(),key=lambda s:s.frequency),None,None,True,case.variant)


def export_csv(path,results):
    # Include hole state and physical assumptions: amplitudes have no Pa calibration.
    with Path(path).open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['mouthpiece','hole_state','frequency_Hz','cavity_response_relative',
                         'linear_residual','peak_integration_change_relative',
                         'model'])
        for result in results:
            for field in result.fields:
                writer.writerow([result.variant,result.state,field.frequency,field.response,field.residual,
                    '' if result.integration_change is None else result.integration_change,
                    'passive_open_inlet_rigid_walls_floor_piston'])


def note_name(frequency):
    midi=int(round(69+12*np.log2(frequency/440)))
    names=('C','C#','D','D#','E','F','F#','G','G#','A','A#','B')
    return f'{names[midi%12]}{midi//12-1}'


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hole',choices=['open','covered','both'],default='both')
    parser.add_argument('--mouthpiece',choices=['three_piece','one_piece'],default='three_piece')
    parser.add_argument('--start',type=float,default=150)
    parser.add_argument('--stop',type=float,default=1200)
    parser.add_argument('--steps',type=int,default=29)
    parser.add_argument('--device',default=None)
    parser.add_argument('--order',type=int,default=16)
    parser.add_argument('--output',type=Path,default=Path('output/instrument_sweep.csv'))
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    results=[]
    for state in (('open','covered') if args.hole=='both' else (args.hole,)):
        result=sweep(load_case(root,state,args.mouthpiece),args.start,args.stop,args.steps,args.device,args.order,
                     progress=lambda state,f:print(f'{state}: {f.frequency:.2f} Hz, response {f.response:.5g}',flush=True))
        results.append(result)
        print(f'{state}: '+('No interior peak in range' if result.peak is None else
            f'peak candidate {result.peak.frequency:.2f} Hz ({note_name(result.peak.frequency)}); '
            f'integration change {result.integration_change:.3%}'),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    export_csv(args.output,results)
