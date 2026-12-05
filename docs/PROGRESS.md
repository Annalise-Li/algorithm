# Project Progress

Last updated: 2026-12-05

Experiment and training-data procedure:
`docs/EXPERIMENT_PROTOCOL.md`

Closed-loop acceleration control reuse guide:
`docs/ACCELERATION_GOVERNOR.md`

Machine-readable scene inventory and run index:
`experiments/training_catalog.json`

## Branch and Release State

- Development branch: `feature/scenes-20-27`
- Stable first-nine branch: `feature/foundation` at `5211ee8`
- Scenes 10-19 branch: `feature/scenes-10-19` at `3b5c40a`
- Last tested release tag: `v0.2.0-six-scenes`
- Integration branch: `main`
- Merge policy: do not merge into `main` unless explicitly requested.

## Current Scope

The first nine single-vehicle scenes are implemented and confirmed:

1. 车辆直行
2. 车辆停止
3. 车辆跟随
4. 车辆紧急停止
5. 直角转弯
6. U型弯
7. 连续转弯
8. 环形转弯
9. 匝道行驶

Scenes 10-14 are implemented on `feature/scenes-10-19` and are ready for the
next simulator regression:

10. 限速行驶
11. 车辆变道
12. 环岛驶入、驶出
13. 左侧车道超车
14. 辅路驶入、驶出

Scenes 15-19 are implemented on `feature/scenes-10-19` and require first-run
UI validation:

15. 复杂路况超车
16. 上下坡驻车
17. 丁字路口通行
18. 十字路口通行
19. 无保护左转

Scenes 20-27 are implemented on `feature/scenes-20-27`; they have passed code
and unit-test review but have not yet been run in the SmartCar UI:

20. 有行人右转
21. 垂直车道泊车
22. 平行车道泊车
23. 异形车道泊车
24. 斜坡泊车
25. 绿灯禁行
26. 车辆汇入
27. 车辆切出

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

Additional development observations:

| Scene | Latest result | Notes |
|---|---|---|
| 限速行驶 | 110.00 | Full score; no overspeed or acceleration warning |
| 车辆变道 | 110.00 | Completed after bypassing the adjacent-lane cone stop |
| 环岛驶入、驶出 | 110.00 | Full score; no acceleration or road-edge penalty |
| 左侧车道超车 | 110.00 | Full score; no collision or acceleration warning |
| 辅路驶入、驶出 | 110.00 | Completed |
| 复杂路况超车 | 210.00 | Full score; collision and road-edge penalties removed |
| 上下坡驻车 | 210.00 | Full score; reached target and remained in P |
| 丁字路口通行 | 210.00 | Full score; maximum measured acceleration 4.68 m/s^2 |
| 十字路口通行 | 210.00 | Full score; maximum measured acceleration 3.99 m/s^2 |
| 无保护左转 | 210.00 | Full score; existing unprotected-left policy retained |
| 有行人右转 | Pending UI test | Yields to pedestrians near the route and obeys the right-turn signal |
| 垂直车道泊车 | Retest required | Stopped 5.675 m short; PARKING_SLOT was treated as a collision obstacle |
| 平行车道泊车 | Retest required | Stopped 11.242 m short; route also intersected a parked car |
| 异形车道泊车 | Retest required | Stopped 7.274 m short; route also intersected an angled parked car |
| 斜坡泊车 | Retest required | Braked on grade, rolled back, and remained 15.8 m from target |
| 绿灯禁行 | Pending UI test | Holds before a green light while the intersection is blocked |
| 车辆汇入 | Pending UI test | Follows the route and signals the route turn direction |
| 车辆切出 | Pending UI test | Follows the route and signals the route turn direction |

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
- Added turn-signal fields to control commands and passed them through the
  safety supervisor and MetaCar adapter.
- Exposed the nearest forward obstacle's lateral offset so overtaking logic can
  distinguish same-lane traffic from adjacent-lane objects.
- Added a lane-change policy that follows the scene's built-in lateral route,
  uses the right turn signal, and bypasses the generic obstacle stop for the
  adjacent-lane cone.
- Added a left-overtake state machine that shifts the reference path left,
  holds the passing lane, returns to the original lane near the endpoint, and
  signals both transitions.
- Added dedicated speed, lateral-acceleration, brake, and lookahead settings
  for the speed-limit, roundabout, and auxiliary-road scenes.
- Added a monotonic route-progress projection window so a roundabout cannot
  jump between nearby, non-consecutive route segments.
- Removed roundabout cross-track steering feedback, increased its cruise speed,
  and retained smooth pure-pursuit steering. Replay simulation showed zero
  steering direction reversals and approximately 0.93 m maximum path deviation.
- Capped roundabout throttle at 0.025 while absolute steering remains at least
  0.30, with release only below 0.10, preventing throttle jumps throughout the
  entry and exit transitions when curvature falls below the prediction
  threshold.
- Triggered left overtaking from 30 m behind the lead car, expanded overtaking
  observation to 10 m laterally, and disabled route-end braking while passing.
- Kept the overtaking lane active until the lead car disappears from the forward
  route remains, preventing an early return when the lead merely leaves the
  forward sensing corridor during a lane change.
- Require both a clear forward corridor and the final 15 m before merging back;
  stay in the overtaking lane if the lead vehicle is still alongside.
- Increased the overtake throttle gain so the pass can complete before the
  route-end merge zone.
- Start the complex-overtake extra lane change at approximately 20 m from a
  blocked lead instead of 6 m, and require a stable clear corridor before
  returning.
- Scale the return duration with total lane offset so multi-lane returns do not
  cross lane markings at excessive lateral speed.
- Limit throttle to 0.025 while merging back to the original lane; recorded
  collisions and acceleration spikes occurred while the steering angle was
  still large during this phase.
- Added structured traffic-light observations from the MetaCar SDK, including
  straight, left, and right states plus remaining time.
- Added intersection policies for T-junctions, crossroads, and unprotected left
  turns, including trajectory-based stop distance and stop-hold braking.
- Added STOP-sign line extraction with a one-second full stop followed by
  automatic release, so non-signal T-junctions cannot deadlock indefinitely.
- Added a parking policy that treats the scene endpoint as the stopping target
  and selects park gear only after reaching it at low speed.
- Extend the parking control route to the authoritative target point when the
  navigation route ends short of it.
- Compensate for the measured 0.4 m uphill-parking shortfall and send a final
  park command when the adapter closes after scene completion.
- Latch park mode after reaching the real target; the compensated stop point
  previously allowed a brief D re-engagement at the destination.
- Reuse the roundabout steering-throttle hysteresis for T-junctions so full
  steering cannot continue building speed through the turn.
- Reduce the T-junction cruise speed to 2.2 m/s and hold zero throttle while
  the steering guard is active; recorded edge warnings appeared after speed
  rose to 2.5 m/s at full steering.
- Reduce the T-junction cross-track gain from 3.0 to 1.0; the failed run had a
  1.78 m lateral error, enough for the old gain alone to saturate steering.
- Add a 0.005 throttle creep below 0.8 m/s while the T-junction steering guard is
  active; the failed vehicle stopped at zero speed in the middle of the turn.
- Limit T-junction steering command to 0.8; repeated acceleration spikes were
  measured while steering remained at full lock.
- Limit normal T-junction throttle to 0.01; the remaining warning followed a
  0.017 throttle pulse that produced 5.22 m/s^2.
- Lower the T-junction normal throttle cap to 0.005; a 0.01 pulse still produced
  8.91 m/s^2 at approximately 26 s.
- Use the stop-line distance and green remaining time to begin braking before a
  signal changes, rather than reacting only after it turns red.
- Use a 1.0 m/s^2 green-light braking profile without an artificial safety
  margin that causes the vehicle to stop when it could still clear the signal.
- Keep the controller's stronger braking request while approaching a red light
  instead of replacing it with the 0.08 holding brake.
- Reserve 2.5 m before the stop line for the vehicle body and stop the vehicle
  center before that buffer is crossed.
- Cap throttle after a signal hold to 0.005 until the vehicle reaches 2.5 m/s,
  preventing the observed green-light launch acceleration spike.
- Limit ordinary crossroad throttle to 0.02; the first warning occurred when
  signal resume raised throttle to 0.06 without a full stop.
- Added a global closed-loop acceleration guard: acceleration above 3.0 m/s^2
  or a one-step trend predicted above it forces a 0.5 s throttle hold, and
  throttle recovery is limited to 0.2/s.
- Lowered only the one-step prediction trigger to 2.5 m/s^2 after the latest
  S17 run showed both peaks arriving after throttle was already zero.
- Applied the existing 0.005 low-speed launch throttle cap to the full
  crossroad launch below 2.5 m/s; the latest S18 peaks started while speed was
  still below 1.4 m/s.
- Added a separate, lower-speed profile for complex-road overtaking.
- Added structured obstacle observations, including kind, pose, dimensions,
  velocity, and extra SDK information.
- Attached each traffic light to the stop-line center of its matching road.
- Added an isolated post-19 scene controller so scenes 1-19 retain their
  existing policy path.
- Added pedestrian yielding and right-turn signal handling for scene 20.
- Routed scenes 21-24 through the existing target-extension and parking-stop
  profile instead of maintaining a second parking implementation.
- Excluded parking slots, road marks, traffic signs, and traffic lights from
  physical obstacle distance; the parking target had been causing emergency
  braking.
- Added geometry-based parking-route offset using measured ego and obstacle
  widths, with tapered entry and return to the target center.
- Added a slope-parking profile with a 5 m curvature preview, 2.0 m/s target
  speed, and higher low-speed throttle authority to prevent grade rollback.
- Preserved the four failed UI runs and screenshots in
  `experiments/training_catalog.json` and their local `records/` directories.
- Confirmed that scenes 20-27 inherit the global closed-loop acceleration
  governor through `run_episode()`; added an integration test using the
  `绿灯禁行` scene name and the recorded 1.4-to-2.79 m/s^2 rising trend.
- Added a scene-independent online throttle-to-acceleration response model.
  It learns from previous executed throttle and measured acceleration, then
  limits requested throttle to the configured acceleration target. Model state
  persists across episodes in `records/acceleration_model.json`.
- Added blocked-intersection holding for scene 25 and route-turn signaling for
  scenes 26-27.

## Files to Review Next

- `src/aic_drive/control/pure_pursuit.py`
- `src/aic_drive/control/scene_policy.py`
- `src/aic_drive/control/post19_scene_policy.py`
- `src/aic_drive/control/safety.py`
- `src/aic_drive/adapters/metacar.py`
- `src/aic_drive/__main__.py`
- `configs/default.json`

## Pre-Test Audit Gate

Do not start a UI or simulator test until all of the following are true:

1. `python -m unittest discover -s tests -v` passes.
2. `python -m compileall -q src tests` passes.
3. Controllers with existing recordings have been replayed and checked for
   periodic throttle pulses, brake saturation, and turn steering direction.
4. The target-point mapping and scene-specific stop conditions have been
   reviewed against the SDK field definitions.
5. Only after the audit is complete, run scenes from a clean SmartCar
   state.

## Next Test Session

Run scenes 20-27 one at a time after closing any old SmartCar window:

```text
有行人右转 → 垂直车道泊车 → 平行车道泊车 → 异形车道泊车
→ 斜坡泊车 → 绿灯禁行 → 车辆汇入 → 车辆切出
```

Capture:

1. Final score for every scene.
2. Penalty list for scenes below 100.
3. Terminal output containing each `run_dir`.

Raw run logs are stored locally under `records/` and intentionally ignored by
Git. They can be analyzed directly from the workspace.

## Immediate Next Actions

1. Keep scenes 1-9 protected on `feature/foundation`.
2. Keep the confirmed scenes 10-14 protected on `feature/scenes-10-19`.
3. Run first single-scene UI tests for scenes 15-19 and collect telemetry.
4. Run first single-scene UI tests for scenes 20-27 on this branch.
5. Add every run to `experiments/training_catalog.json`.
6. Re-run the full regression after each parameter change.

