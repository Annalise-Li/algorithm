from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from aic_drive.control.pure_pursuit import PurePursuitConfig
from aic_drive.control.safety import SafetyConfig


@dataclass(frozen=True)
class RuntimeConfig:
    dt_s: float = 0.1
    max_steps: int = 2000


@dataclass(frozen=True)
class AppConfig:
    control: PurePursuitConfig = PurePursuitConfig()
    safety: SafetyConfig = SafetyConfig()
    runtime: RuntimeConfig = RuntimeConfig()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AppConfig":
        return cls(
            control=PurePursuitConfig(**data.get("control", {})),
            safety=SafetyConfig(**data.get("safety", {})),
            runtime=RuntimeConfig(**data.get("runtime", {})),
        )


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return AppConfig.from_dict(data)

