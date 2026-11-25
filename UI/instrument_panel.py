"""Instrument loading, fingerings, and cancellable passive-response sweeps."""
from pathlib import Path
import threading
import numpy as np
from PySide6 import QtCore,QtWidgets
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from instrument_analysis import load_case,sweep,export_csv,note_name


class SweepWorker(QtCore.QObject):
    sample=QtCore.Signal(str,object)
    solved=QtCore.Signal(object)
    failed=QtCore.Signal(str)
    finished=QtCore.Signal()
    def __init__(self,cases,start,stop,steps,device,order):
        super().__init__()
        self.cases,self.start,self.stop,self.steps=cases,start,stop,steps
        self.device,self.order=device,order
        self.stop_event=threading.Event()
    @QtCore.Slot()
    def run(self):
        results=[]
        try:
            for case in self.cases:
                result=sweep(case,self.start,self.stop,self.steps,self.device,self.order,
                    progress=lambda state,field:self.sample.emit(state,field),
                    cancelled=self.stop_event.is_set)
                results.append(result)
                if result.cancelled:break
            self.solved.emit(results)
        except Exception as exc:self.failed.emit(str(exc))
        finally:self.finished.emit()


class InstrumentPanel(QtCore.QObject):
    def __init__(self,host,sidebar,right_layout,root):
        super().__init__(host)
        self.host,self.root=host,Path(root)
        self.case_cache={};self.results=[];self.curves={}
        self.load_button=QtWidgets.QPushButton('Load mouthpiece + one-hole bottle')
        sidebar.insertWidget(5,self.load_button)
        self.load_button.clicked.connect(self.load_instrument)
        self.group=QtWidgets.QGroupBox('Instrument resonance test')
        inner=QtWidgets.QVBoxLayout(self.group)
        form=QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.hole=host.combo([('Open','open'),('Covered','covered')])
        self.variant=host.combo([('Three parts','three_piece'),('One piece','one_piece')])
        self.order=host.combo([('Standard (16)',16),('Detailed (32)',32)])
        self.start=QtWidgets.QDoubleSpinBox();self.start.setRange(1,24000);self.start.setValue(150);self.start.setSuffix(' Hz')
        self.stop=QtWidgets.QDoubleSpinBox();self.stop.setRange(1,24000);self.stop.setValue(1200);self.stop.setSuffix(' Hz')
        self.steps=QtWidgets.QSpinBox();self.steps.setRange(3,201);self.steps.setValue(29)
        for text,control in [('Mouthpiece',self.variant),('Finger hole',self.hole),('Integration',self.order),('Sweep start',self.start),('Sweep stop',self.stop),('Samples',self.steps)]:form.addRow(text,control)
        inner.addLayout(form)
        self.compare=QtWidgets.QCheckBox('Compare open and covered');self.compare.setChecked(True);inner.addWidget(self.compare)
        self.sweep_button=QtWidgets.QPushButton('Find resonance peaks');inner.addWidget(self.sweep_button)
        self.peak_button=QtWidgets.QPushButton('Show selected fingering’s peak');inner.addWidget(self.peak_button)
        self.export_button=QtWidgets.QPushButton('Export sweep CSV…');inner.addWidget(self.export_button)
        inner.addWidget(host.label('Passive test with a floor piston and open windway inlet. Jet oscillation and mouth impedance are not modeled.'))
        sidebar.insertWidget(8,self.group)
        self.cancel_button=QtWidgets.QPushButton('Stop after current frequency');sidebar.insertWidget(9,self.cancel_button);self.cancel_button.hide()
        self.progress=QtWidgets.QProgressBar();self.progress.setRange(0,0);self.progress.setMaximumHeight(5);self.progress.setTextVisible(False)
        sidebar.insertWidget(10,self.progress);self.progress.hide()
        self.figure=Figure(figsize=(7,2),facecolor='#151a23',layout='constrained')
        self.canvas=FigureCanvasQTAgg(self.figure);self.canvas.setMinimumHeight(210);self.canvas.setMaximumHeight(260)
        right_layout.addWidget(self.canvas);self.canvas.hide()
        self.axes=self.figure.add_subplot(111)
        self.canvas.mpl_connect('button_press_event',self.click_curve)
        self.sweep_button.clicked.connect(self.run_sweep)
        self.cancel_button.clicked.connect(self.cancel)
        self.hole.currentIndexChanged.connect(self.change_hole)
        self.variant.currentIndexChanged.connect(self.change_variant)
        self.order.currentIndexChanged.connect(self.accuracy_changed)
        self.peak_button.clicked.connect(self.show_peak)
        self.export_button.clicked.connect(self.export)
        self.plot();self.update_enabled()

    def get_case(self,state):
        key=(self.variant.currentData(),state)
        if key not in self.case_cache:self.case_cache[key]=load_case(self.root,state,key[0])
        return self.case_cache[key]
    def change_variant(self):
        self.clear_results()
        if self.host.instrument_case is not None:
            try:self.load_state(self.hole.currentData(),preserve=False)
            except Exception as exc:self.host.on_failed(str(exc))
    def load_instrument(self):
        try:
            self.load_state(self.hole.currentData(),preserve=False)
            self.host.device.setCurrentIndex(1)
            self.host.edges.setChecked(False)
        except Exception as exc:self.host.on_failed(str(exc))
    def load_state(self,state,preserve=True):
        case=self.get_case(state)
        with QtCore.QSignalBlocker(self.hole):self.hole.setCurrentIndex(0 if state=='open' else 1)
        self.host.load_mesh(self.root/'models'/case.mesh_path,
            preset=(2,1,self.host.frequency.value()),drive_point=(0,0,4),
            instrument_case=case,preserve_sweep=preserve)
    def change_hole(self):
        if self.host.instrument_case is not None:
            try:self.load_state(self.hole.currentData())
            except Exception as exc:self.host.on_failed(str(exc))
    def clear_results(self):
        self.results=[];self.curves={};self.plot();self.update_enabled()
    def accuracy_changed(self):
        self.clear_results();self.host.invalidate_result()
    def sync(self,preserve=False):
        active=self.host.instrument_case is not None
        if not preserve:self.clear_results()
        self.canvas.setVisible(active)
        self.update_enabled()
    def update_enabled(self):
        busy=self.host.thread is not None
        active=self.host.instrument_case is not None
        self.load_button.setEnabled(not busy);self.group.setEnabled(active and not busy)
        self.host.face.setEnabled(not busy and not active)
        self.host.units.setEnabled(not busy and not active)
        self.host.domain.setEnabled(not busy and not active)
        self.peak_button.setEnabled(not busy and any(r.state==self.hole.currentData() and r.peak for r in self.results))
        self.export_button.setEnabled(not busy and bool(self.results))
    def busy(self,value):
        self.progress.setVisible(value);self.cancel_button.setVisible(value)
        self.update_enabled()
    def run_sweep(self):
        host=self.host
        if host.instrument_case is None or host.thread is not None:return
        if self.start.value()>=self.stop.value():
            host.status.setText('Sweep start must be below sweep stop.');return
        self.clear_results()
        states=['open','covered'] if self.compare.isChecked() else [self.hole.currentData()]
        worker=SweepWorker([self.get_case(s) for s in states],self.start.value(),self.stop.value(),
            self.steps.value(),host.device.currentData(),self.order.currentData())
        host.thread=QtCore.QThread(host);host.worker=worker;worker.moveToThread(host.thread)
        host.thread.started.connect(worker.run)
        worker.sample.connect(self.on_sample);worker.solved.connect(self.on_done);worker.failed.connect(host.on_failed)
        worker.finished.connect(worker.deleteLater);worker.finished.connect(host.thread.quit)
        host.thread.finished.connect(host.on_finished);host.thread.finished.connect(host.thread.deleteLater)
        for control in host.controls:control.setEnabled(False)
        host.status.setText('Sweeping the assembled instrument; refining and checking peaks…')
        self.busy(True);host.thread.start()
    def cancel(self):
        if isinstance(self.host.worker,SweepWorker):
            self.host.worker.stop_event.set()
            self.host.status.setText('Stopping after the current frequency finishes…')
    @QtCore.Slot(str,object)
    def on_sample(self,state,field):
        self.curves.setdefault(state,[]).append(field)
        self.host.status.setText(f'{state.title()} hole: {field.frequency:.2f} Hz\nCavity response {field.response:.4g} (relative)')
        self.plot()
    @QtCore.Slot(object)
    def on_done(self,results):
        self.results=results
        current=next((r for r in results if r.state==self.hole.currentData()),None)
        if current and current.fields:self.show_field(current.state,current.peak or current.fields[-1])
        messages=[]
        for result in results:
            if result.cancelled:messages.append(f'{result.state.title()}: cancelled');continue
            if result.peak is None:messages.append(f'{result.state.title()}: no interior peak in range');continue
            frequency=result.peak.frequency
            messages.append(f'{result.state.title()} peak candidate: {frequency:.2f} Hz ({note_name(frequency)})')
            messages.append(f'Integration change: {result.integration_change:.2%}'+
                (' — use Detailed integration' if result.integration_change>.02 else ''))
        self.host.status.setText('\n'.join(messages)+'\nPassive resonance candidates; physical tuning still required.')
        self.plot()
    def show_field(self,state,field):
        if self.host.instrument_case.state!=state:self.load_state(state)
        with QtCore.QSignalBlocker(self.host.frequency):self.host.frequency.setValue(field.frequency)
        self.host.pressure=field.pressure;self.host.render_mesh()
    def show_peak(self):
        if self.host.thread is not None:return
        result=next((r for r in self.results if r.state==self.hole.currentData()),None)
        if result and result.peak:self.show_field(result.state,result.peak)
    def plot(self):
        ax=self.axes;ax.clear();ax.set_facecolor('#131923')
        ax.tick_params(colors='#b7c5d5',labelsize=9)
        for spine in ax.spines.values():spine.set_color('#3c4a60')
        ax.set_xlabel('Frequency (Hz)',color='#b7c5d5',fontsize=9)
        ax.set_ylabel('Response (relative dB)',color='#b7c5d5',fontsize=9)
        reference=max((f.response for fs in self.curves.values() for f in fs),default=1.)
        for state,fields in self.curves.items():
            fields=sorted(fields,key=lambda f:f.frequency)
            values=[20*np.log10(max(f.response,1e-30)/max(reference,1e-30)) for f in fields]
            ax.plot([f.frequency for f in fields],values,'.-',color='#a9e6d5' if state=='open' else '#ffbe74',label=state.title(),markersize=3)
        ax.set_xlim(self.start.value(),max(self.start.value()+1,self.stop.value()))
        ax.set_ylim(-55,3);ax.grid(color='#2c3747',alpha=.7)
        if self.curves:
            legend=ax.legend(loc='lower right',facecolor='#1c2330',edgecolor='#3c4a60',fontsize=9)
            for text in legend.get_texts():text.set_color('#e5eaf2')
        self.canvas.draw_idle()
    def click_curve(self,event):
        if event.inaxes is not self.axes or self.host.thread is not None:return
        state=self.hole.currentData();fields=self.curves.get(state,[])
        if fields:
            field=min(fields,key=lambda f:abs(f.frequency-event.xdata))
            self.show_field(state,field)
            self.host.status.setText(f'{state.title()} hole · {field.frequency:.2f} Hz\nResponse {field.response:.4g} (relative); residual {field.residual:.2e}')
    def export(self):
        path,_=QtWidgets.QFileDialog.getSaveFileName(self.host,'Export sweep','instrument_sweep.csv','CSV (*.csv)')
        if path:
            try:export_csv(path,self.results)
            except Exception as exc:self.host.on_failed(str(exc))
