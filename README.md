# Project setup

Use **64-bit Python 3.13** and Windows PowerShell. Open PowerShell in the project
root, the folder containing `requirements.txt`.

## Create the environment and install dependencies

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r UI\requirements.txt
```

These commands use the virtual environment directly; activation is not required.
An NVIDIA GPU is optional. CPU mode is available.

## Local example models

The `models/` folder is ignored by Git. To use the bottle/mouthpiece presets,
copy the provided `models/` folder into the project root. Keep its OBJ files,
JSON files, and Python generators together.

## Start the program

```powershell
.\.venv\Scripts\python.exe UI\app.py
```

## Hand model

Regenerate the MuJoCo hand models from `hand/hand_left.toml` and `hand/hand_right.toml`, then
inspect one. The `_free` variant gives the wrist a free joint.

```powershell
.\.venv\Scripts\python.exe hand\hand_model.py
.\.venv\Scripts\python.exe -m mujoco.viewer --mjcf hand\hand_left.xml
```

## Optional: model generation and tests

With the local `models/` folder in place:

```powershell
.\.venv\Scripts\python.exe -m pip install -r models\requirements-models.txt -r requirements-test.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
