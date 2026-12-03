# Project Progress

Last updated: 2026-12-03

## Branch and Release State

- Development branch: `feature/foundation`
- Last tested release tag: `v0.2.0-six-scenes`
- Integration branch: `main`
- Merge policy: do not merge into `main` unless explicitly requested.

## Current Scope

The first six single-vehicle scenes are implemented:

1. 车辆直行
2. 车辆停止
3. 车辆跟随
4. 车辆紧急停止
5. 直角转弯
6. U型弯

The entry point supports several scenes in one process:

```powershell
cd C:\Users\deng\Desktop\算法大赛\algorithm
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m aic_drive --adapter metacar --sessions 6
```

Start each scene only after the terminal reports the next session number.

## Last UI Test Results

These scores were recorded before the latest tuning commit and are retained for
regression comparison:

| Scene | Score | Observed issue |
|---|---:|---|
| 车辆直行 | 100.00 | Passed |
| 车辆停止 | 87.66 | Stopped about 0.4 m before the route endpoint |
| 车辆跟随 | 100.00 | Passed |
| 车辆紧急停止 | 77.09 | Generic obstacle guard braked earlier than the required 5 m gap |
| 直角转弯 | 100.00 | Passed |
| U型弯 | 0.00 | Repeated road-edge penalties and failed to finish before max steps |

Official scoring is shown in the SmartCar UI. The SDK does not return the score,
so `total_reward` in the terminal remains an internal placeholder.

## Changes After the Last UI Test

- Removed acceleration-warning-triggered hard braking.
- Kept acceleration warnings in telemetry without interrupting longitudinal
  control.
- Reduced the generic obstacle protection threshold so scene logic controls the
  required 5 m follow and emergency-stop distances.
- Tightened route-end stopping tolerance to 0.15 m.
- Added curvature-aware speed control.
- Reduced lookahead distance for tight turns.
- Raised the U-turn straight-section target speed and let curvature reduce it
  automatically near the turn.
- Added `--sessions N` for batch scene evaluation.
- Added run telemetry for maximum speed, maximum absolute acceleration, and
  safety event counts.

## Files to Review Next

- `src/aic_drive/control/pure_pursuit.py`
- `src/aic_drive/control/scene_policy.py`
- `src/aic_drive/control/safety.py`
- `src/aic_drive/adapters/metacar.py`
- `src/aic_drive/__main__.py`
- `configs/default.json`

## Next Test Session

Run all six scenes again after closing any old SmartCar window:

```text
车辆直行 → 车辆停止 → 车辆跟随 → 车辆紧急停止 → 直角转弯 → U型弯
```

Capture:

1. Final score for every scene.
2. Penalty list for scenes below 100.
3. Terminal output containing each `run_dir`.

Raw run logs are stored locally under `records/` and intentionally ignored by
Git. They can be analyzed directly from the workspace.

## Immediate Next Actions

1. Confirm no regression in the three currently passing scenes.
2. Improve stop-position accuracy if `车辆停止` remains below 100.
3. Improve emergency-stop distance if `车辆紧急停止` remains below 100.
4. Verify U-turn completion and road-edge penalties with the new curvature
   controller.
5. Commit the next tuning pass only after the six-scene regression is reviewed.

