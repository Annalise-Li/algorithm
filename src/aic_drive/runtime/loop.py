from __future__ import annotations

from dataclasses import dataclass

from aic_drive.control.safety import SafetySupervisor
from aic_drive.domain import Observation, StepResult
from aic_drive.protocols import Algorithm, SimulatorAdapter
from aic_drive.runtime.recording import RunRecorder


@dataclass(frozen=True)
class EpisodeSummary:
    steps: int
    total_reward: float
    done: bool
    duration_s: float
    final_observation: Observation
    info: dict

    def to_dict(self) -> dict:
        return {
            "steps": self.steps,
            "total_reward": self.total_reward,
            "done": self.done,
            "duration_s": self.duration_s,
            "final_observation": self.final_observation.to_dict(),
            "info": dict(self.info),
        }


def run_episode(
    adapter: SimulatorAdapter,
    algorithm: Algorithm,
    *,
    safety: SafetySupervisor | None = None,
    recorder: RunRecorder | None = None,
    max_steps: int = 2000,
    dt_s: float = 0.1,
) -> EpisodeSummary:
    observation = adapter.reset()
    algorithm.reset(observation)
    if safety is not None:
        safety.reset()

    total_reward = 0.0
    max_speed_mps = 0.0
    max_abs_acceleration_mps2 = 0.0
    safety_event_counts: dict[str, int] = {}
    previous_observation_timestamp_s = observation.timestamp_s
    steps = 0
    last_result: StepResult | None = None
    done = False

    if recorder is not None:
        recorder.start(
            {
                "adapter": type(adapter).__name__,
                "algorithm": type(algorithm).__name__,
                "dt_s": dt_s,
                "max_steps": max_steps,
            }
        )

    for step in range(max_steps):
        raw_command = algorithm.step(observation)
        if safety is None:
            command = raw_command
            reasons: tuple[str, ...] = ()
        else:
            actual_dt_s = observation.timestamp_s - previous_observation_timestamp_s
            if actual_dt_s <= 0.0:
                actual_dt_s = dt_s
            decision = safety.apply(raw_command, observation, actual_dt_s)
            command = decision.command
            reasons = decision.reasons

        last_result = adapter.step(command)
        total_reward += last_result.reward
        max_speed_mps = max(max_speed_mps, abs(observation.ego.speed_mps))
        max_abs_acceleration_mps2 = max(
            max_abs_acceleration_mps2,
            abs(observation.ego.acceleration_mps2),
        )
        for reason in reasons:
            safety_event_counts[reason] = safety_event_counts.get(reason, 0) + 1
        steps = step + 1
        if recorder is not None:
            recorder.record_step(
                step=step,
                observation=observation,
                raw_command=raw_command,
                command=command,
                safety_reasons=reasons,
                result=last_result,
            )
        previous_observation_timestamp_s = observation.timestamp_s
        observation = last_result.observation
        if last_result.done:
            done = True
            break

    info = dict(last_result.info) if last_result is not None else {}
    info.update(
        {
            "max_speed_mps": max_speed_mps,
            "max_abs_acceleration_mps2": max_abs_acceleration_mps2,
            "safety_event_counts": safety_event_counts,
        }
    )
    if not done:
        info["reason"] = "max_steps_reached"
    if recorder is not None:
        recorder.finish(
            {
                "steps": steps,
                "total_reward": total_reward,
                "done": done,
                "info": info,
            }
        )

    return EpisodeSummary(
        steps=steps,
        total_reward=total_reward,
        done=done,
        duration_s=observation.timestamp_s,
        final_observation=observation,
        info=info,
    )

