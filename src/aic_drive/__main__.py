from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aic_drive.adapters.mock import MockBicycleAdapter
from aic_drive.config import load_config
from aic_drive.control.pure_pursuit import PurePursuitController
from aic_drive.control.scene_policy import SceneAwareController
from aic_drive.control.safety import SafetySupervisor
from aic_drive.runtime.loop import run_episode
from aic_drive.runtime.recording import RunRecorder


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "default.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the AIC drive stack.")
    parser.add_argument(
        "--adapter",
        choices=("mock", "metacar"),
        default="mock",
        help="Simulator adapter to use.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_default_config_path(),
        help="Runtime configuration JSON.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum number of simulation steps; defaults to the config value.",
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=Path("records"),
        help="Directory used to store replayable runs.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_config(args.config)
    controller = SceneAwareController(
        follower=PurePursuitController(config.control)
    )
    safety = SafetySupervisor(config.safety)
    if args.adapter == "metacar":
        from aic_drive.adapters.metacar import MetacarAdapter

        adapter = MetacarAdapter()
        print(
            "Waiting for the MetaCar scene on 127.0.0.1:5061/5063...",
            file=sys.stderr,
            flush=True,
        )
    else:
        adapter = MockBicycleAdapter()

    recorder = RunRecorder(args.record_dir) if args.record_dir else None
    try:
        summary = run_episode(
            adapter=adapter,
            algorithm=controller,
            safety=safety,
            recorder=recorder,
            max_steps=args.max_steps or config.runtime.max_steps,
            dt_s=config.runtime.dt_s,
        )
    except KeyboardInterrupt:
        return 130
    finally:
        adapter.close()
        if recorder is not None:
            recorder.close()

    print(
        json.dumps(
            {
                **summary.to_dict(),
                "run_dir": str(recorder.run_dir) if recorder else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if summary.done else 1


if __name__ == "__main__":
    raise SystemExit(main())

