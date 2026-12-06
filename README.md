# AIC Autonomous Driving Foundation

This repository contains a platform-agnostic foundation for the AIC autonomous
driving simulation challenge, plus an adapter for the official single-vehicle
MetaCar SDK.

## Current Branch Policy

- `main` is the stable integration branch.
- Active development for the scenes 20-27 rewrite stays on
  `feature/scenes-20-27-rewrite`.
- Do not merge into `main` unless the project owner explicitly asks for a merge.

## Implemented

- Strict domain models for observations, ego state, routes, commands, and results.
- Simulator and algorithm protocols.
- Pure Pursuit path tracking and basic speed control.
- Safety supervision for steering rate, overspeed, and obstacle distance.
- Runtime loop with raw/applied command recording.
- JSONL replay and run metadata.
- Offline kinematic bicycle adapter for end-to-end testing.
- MetaCar `SceneAPI` adapter and `--adapter metacar` entry point.
- Hybrid A* parking planner with forward/reverse motion primitives.
- Structured obstacle rectangles and parking-slot heading constraints.
- Roadway-side staging, stop-before-planning, and reverse-aware parking control.
- Standard-library test suite.

Reusable control notes:

- `docs/ACCELERATION_GOVERNOR.md`
- `docs/PARKING_GENERALIZATION.md`

## Layout

```text
src/aic_drive/
  adapters/        mock and official MetaCar simulator adapters
  control/         geometry, Pure Pursuit, and safety supervision
  runtime/         episode loop, recording, and replay
  config.py        configuration schema and JSON loader
  domain.py        platform-independent data models
  protocols.py     algorithm and simulator interfaces
configs/           versioned runtime configuration
tests/             unit and end-to-end tests
```

## Run

The offline foundation uses only the Python standard library.

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python -m aic_drive
```

Install the pinned SDK into the project virtual environment before connecting:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m aic_drive --adapter metacar
```

Start the scene from the platform only after the adapter is waiting. MetaCar
0.4.0 listens for scene data on `127.0.0.1:5061` and the camera stream on
`127.0.0.1:5063`; `5049` is not a SceneAPI data port in this SDK version.
Runs are recorded under `records/` by default.

To evaluate several downloaded scenes in one process, keep the command running
with `--sessions` and start the scenes in the client one after another:

```powershell
.\.venv\Scripts\python.exe -m aic_drive --adapter metacar --sessions 6
```

Start only one SmartCar scene window at a time. If a failed launch leaves a
concatenated scene JSON cache, close every SmartCar window and repair the cache:

```powershell
.\.venv\Scripts\python.exe .\scripts\repair_scene_cache.py
```

To save a replay:

```powershell
python -m aic_drive --record-dir records
```

## Official SDK Integration Point

`MetacarAdapter` maps the official observation into
`aic_drive.domain.Observation`. Multi-vehicle scenarios still need a separate
adapter based on `metacar_multiagent.ScenarioTaskAPI`.
