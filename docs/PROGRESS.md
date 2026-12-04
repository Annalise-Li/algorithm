# Project Progress

Last updated: 2026-12-04

## Branch and Release State

- Development branch: `feature/foundation`
- Last tested release tag: `v0.2.0-six-scenes`
- Integration branch: `main`
- Merge policy: do not merge into `main` unless explicitly requested.

## Current Scope

The first nine single-vehicle scenes have been exercised:

1. 车辆直行
2. 车辆停止
3. 车辆跟随
4. 车辆紧急停止
5. 直角转弯
6. U型弯
7. 连续转弯
8. 环形转弯
9. 匝道行驶

The entry point supports several scenes in one process:

```powershell
cd C:\Users\deng\Desktop\算法大赛\algorithm
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m aic_drive --adapter metacar --sessions 6
```

Start each scene only after the terminal reports the next session number.

## Latest UI Test Results

Recorded on 2026-12-04 with isolated single-scene runs:

| Scene | Score | Observed issue |
|---|---:|---|
| 车辆直行 | 110.00 | Full score, including the acceleration bonus |
| 车辆停止 | 110.00 | Full score |
| 车辆跟随 | 110.00 | Full score |
| 车辆紧急停止 | 110.00 | Full score; final center gap 5.008 m |
| 直角转弯 | 110.00 | Full score |
| U型弯 | 110.00 | Full score; no road-edge penalty |
| 连续转弯 | 110.00 | Full score; no road-edge penalty |
| 环形转弯 | 110.00 | Full score in 94.78 s; no road-edge penalty |
| 匝道行驶 | 110.00 | Full score in 60.00 s; no road-edge penalty |

Official scoring is shown in the SmartCar UI. The SDK does not return the score,
so `total_reward` in the terminal remains an internal placeholder.

## Changes After the Latest UI Test

- Mapped `SceneStatus.end_point` into the observation and use it as the
  authoritative `车辆停止` target instead of assuming the route's last point is
  the scoring point.
- Disabled route-end stopping for follow and emergency-stop scenes, where the
  route endpoint is not the required 5 m vehicle gap.
- Replaced the emergency-stop full-brake trigger with a bounded approach-speed
  curve based on the remaining distance to the 5 m target gap.
- Removed the fixed base throttle that caused periodic speed pulses around the
  target speed and repeated acceleration warnings.
- Reduced maximum throttle, brake command, and braking gain; lowered route-end
  deceleration so stopping begins earlier and avoids the final hard stop.
- Added shorter lookahead on curved paths and signed cross-track feedback. At
  the previous U-turn maximum deviation (0.66 m), the new command turns back
  toward the path instead of continuing to understeer outward.
- Added regression tests for target-point mapping, target-point stopping,
  emergency-stop behavior, signed cross-track distance, and steering feedback.
- Added a scene-specific U-turn cross-track gain and complex-curve throttle cap.
- Added bounded obstacle slowdown braking and bypassed generic obstacle braking
  for scenes whose gap is controlled by scene policy.
- Added an acceleration guard that suppresses additional throttle once measured
  acceleration exceeds the guard threshold.
- Increased ringing-turn travel speed and disabled its route-end braking so the
  452.9 m route completes inside the 100 s scoring limit.
- Added scene-specific throttle gain, throttle cap, lateral-acceleration limit,
  and curve lookahead overrides without changing the confirmed first-seven
  scene profiles.
- Tuned the ringing turn with a 3.0 m curve lookahead and short-lookahead
  cross-track correction. The final UI run completed in 94.78 s with a
  110.00 score and no road-edge penalty.
- Disabled unnecessary route-end braking for the ramp scene and raised its
  curve throughput. The final UI run completed in 60.00 s with a 110.00 score.

## Files to Review Next

- `src/aic_drive/control/pure_pursuit.py`
- `src/aic_drive/control/scene_policy.py`
- `src/aic_drive/control/safety.py`
- `src/aic_drive/adapters/metacar.py`
- `src/aic_drive/__main__.py`
- `configs/default.json`

## Pre-Test Audit Gate

Do not start a UI or simulator test until all of the following are true:

1. `python -m unittest discover -s tests -v` passes.
2. `python -m compileall -q src tests` passes.
3. New controller outputs have been replayed against the latest recorded
   runs and checked for periodic throttle pulses, brake saturation, and turn
   steering direction.
4. The target-point mapping and scene-specific stop conditions have been
   reviewed against the SDK field definitions.
5. Only after the audit is complete, run scenes from a clean SmartCar
   state.

## Next Test Session

Run scenes again after closing any old SmartCar window:

```text
车辆直行 → 车辆停止 → 车辆跟随 → 车辆紧急停止 → 直角转弯 → U型弯
→ 连续转弯 → 环形转弯 → 匝道行驶
```

Capture:

1. Final score for every scene.
2. Penalty list for scenes below 100.
3. Terminal output containing each `run_dir`.

Raw run logs are stored locally under `records/` and intentionally ignored by
Git. They can be analyzed directly from the workspace.

## Immediate Next Actions

1. Preserve the confirmed 110-point behavior for scenes 1-9.
2. Keep future controller changes scoped behind scene-specific settings.
3. Re-run the full nine-scene regression only after another code audit.

