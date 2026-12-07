# Scenes 20-27 Rewrite

## Reason

The previous `feature/scenes-20-27` implementation relied on route offsets and
scene-specific tuning. Real UI runs stopped before reaching targets. It was
retained for failure analysis and is not merged into this branch.

This rewrite starts from the verified `feature/scenes-10-19` baseline.

## Architecture

### Scene 20 and 25-27

- Extend the provided route to the authoritative `SceneEndPoint`.
- Obey traffic-light turn states.
- Yield to pedestrians near the future route.
- Detect blocked intersections.
- Signal route turns for merge and exit.

### Scenes 21-24

Parking uses a Hybrid A* planner with:

- State `(x, y, heading)`.
- Forward and reverse motion primitives.
- Multiple steering angles.
- Oriented vehicle and obstacle rectangles.
- SAT collision checks.
- Final position and heading constraints from `PARKING_SLOT`.
- A two-stage search: 4,000-node fast attempt, then 14,000-node fallback.

Parallel parking is split into two stages:

1. Follow the driving lane past the target slot.
2. Stop beside the parked vehicle on the far side of the slot, on the
   roadway side, and only then plan the reverse maneuver.

The staging direction is selected from the ego travel direction, not from the
vector pointing back toward the approaching vehicle. This distinction prevents
the car from entering a parallel slot from the sidewalk side.

Perpendicular parking also receives an entrance stage. The controller extends
the slot axis toward the ego, stops on the roadway side of the entrance, and
plans from that stationary pose. This avoids asking Hybrid A* to solve a
near-singular turn from an arbitrary point on the curved approach.

The final heading is always the authoritative slot heading. The planner may not
substitute the opposite direction merely because it is closer to the approach
angle. All parking scenes must also contain a reverse segment of at least
0.5 m; forward-only entry is rejected.

Perpendicular parking has an additional pull-forward of `0.8 * ego_length`
after the slot entrance. This delays the first R gear change until the front
corner and rear swing have enough clearance from adjacent parked vehicles.

Stage acceptance (`0.25 m`) and final-plan triggering (`7.5 m`) are separate.
The previous shared threshold allowed a parallel stage to be declared reached
while it was still outside the planner's feasible set.

The executor:

- Stops and removes measurement latency before planning from a moving pose.
- Densifies the planned motion primitives to 0.2 m path samples.
- Uses direction-aware pure pursuit, including the sign change required while
  reversing.
- Stops at cusps before changing between D and R.
- Brakes before selecting P at the goal.
- Replans after a two-second no-progress stall instead of holding throttle
  forever against an obstacle.
- Limits parking throttle to a low-speed envelope outside the shared
  acceleration governor.

The shared safety layer also applies measured acceleration feedback, one-step
trend prediction, zero-throttle hold time, online throttle-to-acceleration
learning, and throttle-rise limiting.

## References

Algorithm concepts were reviewed from:

- `Pandas-Team/Automatic-Parking` for staged parking and circular-arc geometry.
- `johnviljoen/hybrid_a_star` for Hybrid A*, Reeds-Shepp, forward/reverse
  primitives, and rectangular collision checking.

No GPL source code was copied. The implementation in this repository is
clean-room.

## Verification

- Unit tests cover obstacle mapping, route-target extension, pedestrian
  yielding, blocked green lights, Hybrid A* parking, and D/R cusp changes.
- Real slot, parked-car, and ego dimensions from recorded runs are replayed
  through a kinematic bicycle simulator.
- Parallel parking is tested from a roadway-side pose past the slot and must
  contain a reverse segment.
- Perpendicular and irregular parking are tested from recorded approach poses.
- The complete standard-library test suite passes.
- SmartCar UI validation remains the release gate; offline replay is not
  treated as a UI success.
