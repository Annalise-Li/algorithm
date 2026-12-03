from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from aic_drive.domain import ControlCommand, Observation, StepResult


def _json_line(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n"


@dataclass(frozen=True)
class ReplayFrame:
    step: int
    observation: Observation
    raw_command: ControlCommand
    command: ControlCommand
    safety_reasons: tuple[str, ...]
    result: StepResult

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReplayFrame":
        return cls(
            step=int(data["step"]),
            observation=Observation.from_dict(data["observation"]),
            raw_command=ControlCommand.from_dict(data["raw_command"]),
            command=ControlCommand.from_dict(data["command"]),
            safety_reasons=tuple(str(reason) for reason in data.get("safety_reasons", [])),
            result=StepResult(
                observation=Observation.from_dict(data["result"]["observation"]),
                done=bool(data["result"]["done"]),
                reward=float(data["result"].get("reward", 0.0)),
                info=dict(data["result"].get("info", {})),
            ),
        )


class RunRecorder:
    def __init__(self, root_dir: str | Path) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = Path(root_dir) / f"{timestamp}-{os.getpid()}"
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.metadata_path = self.run_dir / "metadata.json"
        self.steps_path = self.run_dir / "steps.jsonl"
        self._steps_handle = None
        self._started = False

    def start(self, metadata: Mapping[str, Any]) -> None:
        if self._started:
            raise RuntimeError("recorder has already been started")
        payload = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            **dict(metadata),
        }
        self.metadata_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._steps_handle = self.steps_path.open("w", encoding="utf-8")
        self._started = True

    def record_step(
        self,
        *,
        step: int,
        observation: Observation,
        raw_command: ControlCommand,
        command: ControlCommand,
        safety_reasons: tuple[str, ...],
        result: StepResult,
    ) -> None:
        if not self._started or self._steps_handle is None:
            raise RuntimeError("recorder must be started before recording steps")
        self._steps_handle.write(
            _json_line(
                {
                    "step": step,
                    "observation": observation.to_dict(),
                    "raw_command": raw_command.to_dict(),
                    "command": command.to_dict(),
                    "safety_reasons": list(safety_reasons),
                    "result": result.to_dict(),
                }
            )
        )
        self._steps_handle.flush()

    def finish(self, summary: Mapping[str, Any]) -> None:
        summary_path = self.run_dir / "summary.json"
        summary_path.write_text(
            json.dumps(dict(summary), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def close(self) -> None:
        if self._steps_handle is not None:
            self._steps_handle.close()
            self._steps_handle = None


def iter_replay(run_dir: str | Path) -> Iterator[ReplayFrame]:
    steps_path = Path(run_dir) / "steps.jsonl"
    with steps_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield ReplayFrame.from_dict(json.loads(stripped))

