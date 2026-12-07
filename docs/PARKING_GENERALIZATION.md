# Parking Generalization Model

## Purpose

This note records the reusable parking model derived from scenes 21-24. The
goal is not to memorize coordinates by scene number. The controller consumes
parking-slot geometry, adjacent obstacle rectangles, ego dimensions, the route,
and the final slot heading.

## Inputs

Every parking decision uses:

- Ego pose, speed, acceleration, length, and width.
- `PARKING_SLOT` center, heading, length, and width.
- Oriented rectangles for parked cars and other physical obstacles.
- The current ego travel direction.
- The final slot heading tolerance.

Scene names only select the parking family. Coordinates and obstacle IDs are
not embedded in the planner.

## Parking Families

### Parallel and slope parking

Parallel maneuvering requires the ego to pass the slot before reversing:

1. Select the slot axis that agrees with the ego travel direction.
2. Place the staging pose beyond the slot by
   `slot_length / 2 + ego_length / 2 + clearance`.
3. Keep the staging pose on the same side of the slot as the driving lane.
4. Drive to the staging pose and stop.
5. Plan from the stopped pose and reject paths without a meaningful reverse
   segment.

Selecting the slot axis by pointing it back toward the approaching ego is
incorrect. It places the staging pose ahead of the slot and encourages a
sidewalk-side or forward-entry maneuver.

### Perpendicular parking

Move to the roadway-side entrance of the slot before planning. The entrance
pose is found by extending the slot axis from the slot center toward the ego:

```text
stage = slot_center
      + entrance_axis * (slot_length / 2 + ego_length / 2 + clearance)
```

Stop at that entrance pose, then plan into the bay with the slot heading as the
terminal constraint. Planning directly from an arbitrary point on the curved
approach can have no Hybrid A* solution even when the slot itself is reachable.

Before reverse begins, continue in the driving direction by an additional
`0.8 * ego_length`. This is the perpendicular pull-forward stage. Without it,
Hybrid A* selected a forward leg of only about 2.8 m and the vehicle's front
corner struck a parked car while entering the slot. With the rule above, the
first reverse point moves from approximately `y=-2.37` to `y=-5.20`.

The terminal heading is the authoritative `PARKING_SLOT.heading_rad`. It is not
selected by proximity to the approach vector and the opposite heading is not a
substitute. For the perpendicular scene this makes the car reverse into the
bay, align with the adjacent parked cars, and leave the front facing the road.

### Irregular parking

Use the real slot heading rather than forcing the final pose to north, south,
east, or west. The vehicle must satisfy both center position and heading
tolerance before selecting `P`.

## Execution Model

Planning from a moving pose creates a stale path start. Parking therefore uses
this state sequence:

```text
approach -> stop -> plan from stopped pose -> track -> cusp stop -> change gear
-> reverse/forward track -> goal stop -> P
```

The path follower uses:

- 0.2 m densified path samples.
- A forward/reverse direction-aware lookahead.
- The reverse steering sign implied by bicycle kinematics.
- A hard cusp stop before changing to `D`, `R`, or `P`.
- Goal checks on both position and heading.
- Every parking plan must contain at least 0.5 m of reverse travel.
- A no-progress watchdog that aborts the path and replans instead of holding
  throttle indefinitely.
- Speed or actual position progress to exit the initial gear launch phase.
- A 1.2 m path-error hard stop before a diverging path can continue.

MetaCar reports reverse motion as a negative speed. The adapter must expose its
absolute magnitude because gear selection already carries direction. Clamping
the value to zero previously caused the launch guard to remain active forever.

Stage acceptance and plan triggering are separate thresholds. A stage pose
must be reached within `0.25 m`, while the final planner may trigger from up to
`7.5 m`. Combining these into one threshold caused the vehicle to accept a
pose that was still too far from the slot and then fail to trigger the reverse
plan. The angled irregular slot must be planned from before the front parked
car blocks the approach; stopping at `6.12 m` was already too late.

## Longitudinal Control

Parking throttle is capped at `0.012` and uses a low gain. The speed-error gain
is high enough that a stationary vehicle requests the full `0.012` at reverse
launch. Lower requests (`0.008`) were observed to leave the vehicle stationary
in R until the stall watchdog incorrectly replanned the path.

This is a local
low-speed envelope, not a replacement for the shared safety layer.

The shared `SafetySupervisor` also contributes:

- Measured acceleration soft limit.
- One-step acceleration trend prediction.
- Minimum zero-throttle hold.
- Online throttle-to-acceleration response learning.
- Throttle-rise limiting.

The model learns within the episode from physical response. It does not assign
different throttle constants to scene numbers.

## Failure Labels

Training records preserve all of these outcomes:

- `wrong_longitudinal_stage`: staged ahead of the slot or approached against
  travel direction.
- `sidewalk_side_entry`: first reverse/crossing violates the roadway-side
  staging constraint.
- `stale_plan_origin`: planning started while the vehicle was still moving.
- `cusp_without_stop`: gear changed before the vehicle stopped.
- `slot_heading_error`: position reached but terminal heading is outside
  tolerance.
- `selected_p_unfinished`: `P` selected without task completion or score.
- `stall_no_progress`: commanded D/R throttle with no movement over time.
- `acceleration_limit`: platform acceleration warning event.

## Verification Matrix

| Family | Required checks |
|---|---|
| Perpendicular | Slot center reached, final heading within tolerance, no parked-car overlap |
| Parallel | Stage past slot, stage on roadway side, reverse distance >= 0.5 m, D/R cusp stop, final pose reached |
| Perpendicular | Entrance stage within 0.25 m, 0.8 * ego length pull-forward, final heading within tolerance |
| Irregular | Real slot heading used, adjacent rotated car rectangles respected, planning begins at 7.0 m |
| Slope | Same parallel staging and reverse constraints; P only after full stop |

Offline replay from recorded real geometry is a pre-check. The SmartCar UI run
remains the acceptance test because acceleration response, steering rate,
contact dynamics, and scoring are not fully reproduced by the bicycle model.
