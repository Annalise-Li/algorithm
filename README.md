# AIC Autonomous Driving Foundation

This repository contains a platform-agnostic foundation for the AIC autonomous
driving simulation challenge. It intentionally does not depend on the official
SDK until the SDK, task package, and field whitelist are available.

## Current Branch Policy

- `main` is the stable integration branch.
- Active development stays on `feature/foundation`.
- Do not merge into `main` unless the project owner explicitly asks for a merge.

## Implemented

- Strict domain models for observations, ego state, routes, commands, and results.
- Simulator and algorithm protocols.
- Pure Pursuit path tracking and basic speed control.
- Safety supervision for steering rate, overspeed, and obstacle distance.
- Runtime loop with raw/applied command recording.
- JSONL replay and run metadata.
- Offline kinematic bicycle adapter for end-to-end testing.
- Standard-library test suite.

## Layout

```text
src/aic_drive/
  adapters/        simulator adapters; official SDK adapter will be added here
  control/         geometry, Pure Pursuit, and safety supervision
  runtime/         episode loop, recording, and replay
  config.py        configuration schema and JSON loader
  domain.py        platform-independent data models
  protocols.py     algorithm and simulator interfaces
configs/           versioned runtime configuration
tests/             unit and end-to-end tests
```

## Run

The current foundation uses only the Python standard library.

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python -m aic_drive
```

To save a replay:

```powershell
python -m aic_drive --record-dir records
```

## Official SDK Integration Point

Implement `SimulatorAdapter` from `src/aic_drive/protocols.py` and map the
official observation into `aic_drive.domain.Observation`. Algorithm code should
consume only the standardized observation fields allowed by the task whitelist.
