# Printone Acoustic Viewer

From the repo root, using the solver's Python environment:

```powershell
python -m pip install -r UI/requirements.txt
python UI/app.py
```

## Test the bottle with mouthpiece and finger hole

1. Click **Load mouthpiece + one-hole bottle**. The entire fused assembly loads,
   with millimeters and Exterior air selected automatically. Automatic compute
   uses CUDA when available; the dense linear solve still runs on the CPU.
   Choose **Mouthpiece → One piece** for `mouthpiece_one_piece.stl`, or
   **Three parts** for the original glued cap. Each choice has its own geometry.
2. Select **Open** or **Covered** under Finger hole. Covered restores an ideal
   rigid wall at the side opening. The air inlet and sound window remain open.
3. Use **Solve at frequency** to display complex surface pressure magnitude or
   phase at one frequency. **Show cavity cutaway** exposes the interior walls;
   it changes only the display, not the calculation.
4. Use **Find resonance peaks** to sweep the range. **Compare open and covered**
   tests both states and plots their cavity responses on the same relative dB
   scale. The strongest interior peak in each coarse curve is refined locally,
   then checked with double the integration order. A maximum at an endpoint is
   not reported as a found resonance: expand the range in that case.
5. Switch fingering and click **Show selected fingering's peak**, or click the
   response curve, to display a saved field. Export frequencies, relative
   response, residuals, and integration changes with **Export sweep CSV**.

The stop button cancels between frequency solves. The currently running dense
solve must finish first. Detailed integration is more expensive. Sweeps can
take minutes on CPU; use a short range/fewer samples while exploring.

### What this test represents

This is a **passive forced-response test**, not a simulation of sustained
blowing. A uniformly driven cavity-floor patch has fixed relative integrated
volume velocity across frequency and mesh changes. Three off-wall points in
the cavity measure RMS complex-pressure magnitude. Surface colors and response
amplitudes have no calibration in pascals.

The model includes the cap, its windway, sharp labium, the neck, and side hole.
Glue/tape is idealized as sealing the joints and sleeve clearance. Walls and
the covered hole are perfectly rigid. Outgoing radiation is included; player
mouth impedance, jet feedback, viscosity, thermal losses, and printed wall
leaks/flexibility are omitted. The inlet is open, so the player's mouth may
change the measured playing pitch and damping. A peak is a candidate passive
resonance, not proof that the mouthpiece will whistle or play that exact note.

The integration check compares area-weighted surface pressures at the same
candidate peak with double the quadrature order. It checks integration on a
fixed mesh. **It does not establish mesh convergence or physical accuracy.**
The constant-panel mesh is a prototype discretization, especially coarse along
some windway and neck surfaces. Narrow peaks can be missed by a coarse sweep;
increase samples and repeat. The classic direct BEM's exceptional-frequency
limitations also remain.

### Files and command line

The runtime needs no Boolean modeling library. Pre-generated OBJ boundaries and
their source-patch metadata are in `models/instrument.json` and
`models/instrument_one_piece.json`. These fused models
are simulation geometry and are not additional print parts. The original print
STLs are unchanged.

```powershell
python instrument_analysis.py --hole both --device cuda:0 --start 150 --stop 1200 --steps 29 --output output/instrument_sweep.csv
```

To regenerate the two assembled boundaries after editing the geometry:

```powershell
python -m pip install -r models/requirements-models.txt
python models/generate_simulation_assembly.py
```

## Other meshes

**Open OBJ**, **Load sphere demo**, and **Load bottle test** keep the original
single-triangle Neumann drive. Set units and the interior/exterior domain before
solving. Open triangle surfaces are not supported: an instrument's plastic must
form a closed solid boundary even though its air passages are open.

The revised solver analytically integrates the static single/double layers for
distinct panels, then uses Gaussian quadrature for the smoother Helmholtz
remainder. This avoids the previously observed large thin-wall quadrature error.
Residuals still measure the linear solve rather than discretization accuracy.
