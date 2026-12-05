"""Run `isaaclab play` for the MicroDuck tasks with a camera that follows the robot.

The upstream MicroDuck config fixes the camera at a world-frame point, so on rough
terrain (or with several envs) the ~20 cm robot is a speck. This wrapper swaps in a
TrackingCameraCfg sized for MicroDuck, then hands all CLI args to the normal play
entrypoint unchanged. No IsaacLab files are modified.

Usage (from external/IsaacLab):
    uv run --extra video python ../../scripts/play_follow.py \
        --task IsaacContrib-Velocity-Rough-MicroDuck --rl_library rsl_rl \
        --checkpoint pretrained --num_envs 4 --viz none \
        --video newton --video_length 500 presets=backlash

Env vars (optional) to tune the camera, in metres relative to the robot:
    FOLLOW_EYE="0.6,-0.9,0.35"  FOLLOW_LOOKAT="0.05,0,0.08"  FOLLOW_ENV=0
"""

import os
import sys


def _vec(name: str, default: str) -> tuple[float, float, float]:
    return tuple(float(v) for v in os.environ.get(name, default).split(","))


def main() -> None:
    from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

    import isaaclab_tasks.contrib.microduck.flat_env_cfg as flat_env_cfg

    camera = TrackingCameraCfg(
        eye=_vec("FOLLOW_EYE", "0.6,-0.9,0.35"),
        lookat=_vec("FOLLOW_LOOKAT", "0.05,0,0.08"),
        focal_length=26.0,
        env_index=int(os.environ.get("FOLLOW_ENV", "0")),
        track_path="robot",
        follow_heading=True,
        heading_smoothing_time_constant=0.3,
    )

    # flat_env_cfg's __post_init__ calls VisualizerCfg(eye=..., lookat=...) by module-global
    # name; rough_env_cfg inherits it. Rebinding the name changes both tasks.
    def _follow_visualizer_cfg(*_args, **_kwargs):
        return VisualizerCfg(cameras=[camera])

    flat_env_cfg.VisualizerCfg = _follow_visualizer_cfg

    from isaaclab_rl.entrypoints import run_play_cli

    sys.exit(run_play_cli(sys.argv[1:]) or 0)


if __name__ == "__main__":
    main()
