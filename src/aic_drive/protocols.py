from __future__ import annotations

from typing import Protocol

from aic_drive.domain import ControlCommand, Observation, StepResult


class Algorithm(Protocol):
    def reset(self, observation: Observation) -> None:
        """Reset episode-local state."""

    def step(self, observation: Observation) -> ControlCommand:
        """Return one control command for the current observation."""


class SimulatorAdapter(Protocol):
    def reset(self) -> Observation:
        """Start a new episode and return its first observation."""

    def step(self, command: ControlCommand) -> StepResult:
        """Apply a command and advance the simulator by one time step."""

    def close(self) -> None:
        """Release simulator or SDK resources."""

