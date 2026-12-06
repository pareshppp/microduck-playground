# Microduck Playground

A hands-on, simulation-first walk through training the Microduck, a small bipedal robot duck, with [Isaac Lab 3.0](https://github.com/isaac-sim/IsaacLab). It runs from walking, to obstacle avoidance, to a language layer and beak manipulation.

It follows two NVIDIA blog posts:
- [Train in Simulation, Deploy on a Real Robot: Microduck with Isaac Lab 3.0](https://huggingface.co/blog/nvidia/microduck-isaac-lab-sim-to-real)
- [Microduck Obstacle Avoidance](https://huggingface.co/blog/nvidia/microduck-obstacle-avoidance)

## Where things are

- [PLAN.md](PLAN.md): the phased plan, with a status table at the top.
- [NOTES.md](NOTES.md): pinned versions, machine and cloud findings, environment quirks, and what each phase taught.
- [experiments/log.md](experiments/log.md): one row per training run.

**Current status:** Phases 0–1 are done (setup, and a pretrained walker playing locally). Phase 2, the task anatomy work, is next.

## Layout

```
PLAN.md  NOTES.md  env.sh
scripts/                 # helper scripts (play_follow.py: play with a robot-tracking camera)
tools/                   # local webapps, starting with the Phase 2 anatomy explorer
cloud/                   # Runpod setup (Phase 4)
experiments/log.md       # run log
docs/                    # write-ups produced by each phase
media/                   # videos (gitignored)
external/IsaacLab/       # Isaac Lab clone (gitignored)
```

## Setup

Tested on WSL2 (Ubuntu) with an RTX 4060 Laptop GPU. The exact IsaacLab commit and dependency versions are in [NOTES.md](NOTES.md).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env"
git clone --filter=blob:none https://github.com/isaac-sim/IsaacLab.git external/IsaacLab
cd external/IsaacLab
git checkout d2624ff83cf153ff798bd1474e2fae46a8cdb037
uv sync --frozen
uv run isaaclab list_envs --keyword MicroDuck --show_presets
```

On a WSLg hybrid-GPU laptop, run `source env.sh` first so OpenGL uses the NVIDIA GPU instead of software rendering.

## Play the pretrained walker

From `external/IsaacLab`:

```bash
source ../../env.sh
uv run --extra video python ../../scripts/play_follow.py \
  --task IsaacContrib-Velocity-Rough-MicroDuck --rl_library rsl_rl \
  --checkpoint pretrained --num_envs 4 --viz none \
  --video viz:newton:tracking --video_length 500 presets=backlash
```

This records a 10 s video from a camera that follows the duck. The first run takes a few minutes while Warp compiles its kernels; later runs take about 45 s. Use `--viz newton` instead of `--viz none` to open the interactive viewer.
