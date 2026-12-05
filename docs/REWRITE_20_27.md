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

The executor:

- Stops before entering a parking maneuver.
- Follows planned steering feedforward with a small heading correction.
- Advances path segments by traveled distance.
- Stops at cusps before changing between D and R.
- Brakes before selecting P at the goal.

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
- Real first-frame geometry from the latest 21-24 runs was replayed through a
  kinematic bicycle simulator.
- Latest replay results reached P for all four parking scenes.
- SmartCar UI validation is still required.
