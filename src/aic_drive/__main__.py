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
        "--sessions",
        type=int,
        default=1,
        help="Number of consecutive MetaCar scenes to evaluate.",
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=Path("records"),
        help="Directory used to store replayable runs.",
    )
    parser.add_argument(
        "--acceleration-model",
        type=Path,
        default=Path("records/acceleration_model.json"),
        help="Persistent online throttle-to-acceleration model state.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.sessions < 1:
        raise SystemExit("--sessions must be at least 1")
    config = load_config(args.config)
    sessions = args.sessions if args.adapter == "metacar" else 1
    all_done = True
    safety = SafetySupervisor(config.safety)
    if args.acceleration_model.exists():
        try:
            safety.load_acceleration_model_state(
                json.loads(
                    args.acceleration_model.read_text(encoding="utf-8")
                )
            )
        except (OSError, ValueError) as exc:
            print(
                f"Could not load acceleration model: {exc}",
                file=sys.stderr,
                flush=True,
            )

    for session_index in range(sessions):
        controller = SceneAwareController(
            follower=PurePursuitController(config.control)
        )
        if args.adapter == "metacar":
            from aic_drive.adapters.metacar import MetacarAdapter

            adapter = MetacarAdapter()
            print(
                f"Waiting for MetaCar scene {session_index + 1}/{sessions} "
                "on 127.0.0.1:5061/5063...",
                file=sys.stderr,
                flush=True,
            )
        else:
            adapter = MockBicycleAdapter()

        recorder = RunRecorder(args.record_dir)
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
            recorder.close()

        all_done = all_done and summary.done
        args.acceleration_model.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        args.acceleration_model.write_text(
            json.dumps(
                safety.acceleration_model_state(),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "session": session_index + 1,
                    **summary.to_dict(),
                    "run_dir": str(recorder.run_dir),
                    "acceleration_model_path": str(
                        args.acceleration_model
                    ),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )

    return 0 if all_done else 1


if __name__ == "__main__":
    raise SystemExit(main())

