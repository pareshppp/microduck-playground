# Microduck Playground — Phased Learn-by-Doing Plan

Sources:
- [Train in Simulation, Deploy on a Real Robot: Microduck with Isaac Lab 3.0](https://huggingface.co/blog/nvidia/microduck-isaac-lab-sim-to-real) (the "walking blog" below)
- [Microduck Obstacle Avoidance](https://huggingface.co/blog/nvidia/microduck-obstacle-avoidance) (the "nav blog" below)

**Guiding principle:** simulation first. Every phase ends with something you ran, measured, and wrote down. Real hardware is Phase 8 and optional.

---

## 0. Compute budget: local vs cloud

**Local machine:** RTX 4060 Laptop (8 GB VRAM), 15 GB RAM in WSL2, 24 CPU threads.

| Work | Where | Why |
|---|---|---|
| Install, `list_envs`, reading configs, debugging | **Local** | No GPU load to speak of |
| Playing pretrained checkpoints (`--num_envs 1–16`) | **Local** | Light load |
| Flat-walk training with 256–1024 envs, a few hundred iterations | **Local** | Fits in 8 GB. Fine for learning what the knobs do, too small to produce a robust policy |
| Reward ablations and DR experiments at small scale | **Local**, many short runs | A fast feedback loop matters more here than final quality |
| ONNX export and inference in a deployment-style loop | **Local** (CPU is fine) | Mirrors what the robot does |
| Full flat or rough training, 4096+ envs, `presets=backlash` | **Runpod** | 8 GB VRAM and 15 GB RAM will run out of memory or take days |
| Obstacle-avoidance training (4096–16384 envs) | **Runpod** | The nav blog's small config took about 6 h on a DGX Spark |
| Hyperparameter or seed sweeps | **Runpod**, several cheaper GPUs in parallel | Spread wide rather than buying one big GPU |

**Cloud GPU picks (check live prices before launching):**
- **RTX 4090 / L40S (24–48 GB):** the default for single-run training. Good price for the speed.
- **H100 / A100 80GB:** only for 16384-env nav runs, or when wall-clock time matters.
- Alternatives with the same workflow: Lambda, Vast.ai (cheaper, less reliable), Modal.
- Always attach a **network volume** for `logs/` and checkpoints, so stopping or terminating a pod doesn't lose runs.

**WSL2 notes:**
- Raise the WSL memory cap in `%UserProfile%\.wslconfig` (`memory=13GB`, `swap=16GB`). Isaac Lab and Newton plus a browser will hit 15 GB quickly.
- The `newton_gl` viewer needs WSLg/OpenGL. If it's flaky, run with `--viz none` and record with `--video`.

---

## Phase 1 — Environment setup and first look (local, ~1 evening)

**Goal:** Isaac Lab 3.0 installed, Microduck tasks visible, a pretrained walker running on screen.

**Do:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env"
git clone --branch main https://github.com/isaac-sim/IsaacLab.git external/IsaacLab
cd external/IsaacLab && uv sync
uv run isaaclab list_envs --keyword MicroDuck --show_presets
```
- Record the IsaacLab commit hash in `NOTES.md`. Both blogs move fast, so pin everything.
- Play the pretrained rough walker checkpoint (URL is in the nav blog) with `--num_envs 4 --viz newton_gl presets=backlash`.

**Learn:** what Isaac Lab 3.0 is, the Newton physics backend with the MJWarp solver, and how task registration and presets work.

**Done when:** you have a video of the pretrained duck walking, saved under `media/`.

---

## Phase 2 — Anatomy of the walking task (local, ~2–3 evenings)

**Goal:** be able to explain every observation, action, reward and termination without looking at the code.

**Read:** `source/isaaclab_tasks/isaaclab_tasks/contrib/microduck/{flat_env_cfg.py, rough_env_cfg.py, agents/rsl_rl_ppo_cfg.py}` and `isaaclab_assets/robots/microduck*`.

**Exercises (write small scripts in `scripts/`):**
1. **Obs inspector:** step the env with zero actions and print each observation term with its slice. Check that the actor sees **61** values (IMU 6 + joint pos 14 + joint vel 14 + last action 14 + velocity command 3 + head command 4 + body command 6) and the critic sees **76**.
2. **Timing check:** confirm `sim.dt=0.005 × decimation=4` gives a **50 Hz** policy rate, and work out what that means for the 20 s episode.
3. **Reward map:** make a table of each reward term's weight and what behavior it shapes (velocity tracking +4, air_time +3, foot_clearance −2, and so on). Mark which terms have curricula.
4. **DR map:** list every randomization (friction 0.7–1.3, encoder bias, mass/COM, BAM friction/armature, pushes, the misaligned and lagged IMU). Next to each, write the real-world effect it stands in for.
5. **Backlash:** read the BAM servo model docs and explain in your own words why the joint position observation reads servo angle plus play.

**Done when:** `docs/task-anatomy.md` exists with the tables above.

---

## Phase 3 — First training runs, small and local (~1 week of evenings)

**Goal:** develop a feel for PPO and reward shaping using cheap runs.

**Do:**
```bash
uv run isaaclab train --rl_library rsl_rl --task IsaacContrib-Velocity-Flat-MicroDuck \
  --num_envs 512 --max_iterations 1500 --visualizer none
```
- **Override `--max_iterations`.** The default is 50,000, scaled by GPU count. Note that the curricula are keyed to iteration numbers (stages at 500–7000), so short runs never reach the late stages. Understand why that matters.
- Watch TensorBoard: mean reward, episode length, per-term rewards, `desired_kl`/learning rate, action std.

**Experiments (one variable at a time, about 30–60 min each):**
- Turn `air_time` off, then turn `foot_clearance` off. What gait appears?
- Halve and double `action_rate_l2`. What happens to jitter compared with tracking?
- Train without vs with `presets=backlash`, then play each policy in the other's environment.
- Try `num_envs` at 256, 512 and 1024 at a fixed wall-clock budget. When does sample throughput stop helping?

**Done when:** `experiments/log.md` has a row per run (config diff, wall time, final metrics, one-line takeaway) and you can predict roughly how a reward change will play out.

---

## Phase 4 — Moving to the cloud: full-scale walker (Runpod, ~1–2 days)

**Goal:** a reproducible cloud training workflow and a properly trained rough-terrain backlash walker.

**Do:**
1. Build a **Docker image** (or a startup script) that clones IsaacLab at your pinned commit, runs `uv sync`, and mounts `/workspace` on a network volume.
2. Run a smoke test on a cheap GPU: 100 iterations of the flat task, so you catch setup bugs before paying for a long run.
3. Train the full run on an RTX 4090 or L40S:
   ```bash
   uv run isaaclab train --rl_library rsl_rl --task IsaacContrib-Velocity-Rough-MicroDuck \
     --num_envs 4096 presets=backlash
   ```
   Decide on `--max_iterations` deliberately. The blog trained on 16 GPUs and the iteration count scales with GPU count. Expect many hours on one GPU, so start with about 10k iterations and compare against the pretrained checkpoint.
4. Pull `logs/` back to your laptop (`runpodctl receive`, rsync, or the volume) and run `play` **locally**.
5. Stop the pod as soon as training ends.

**Learn:** throughput scaling, checkpoint cadence, reproducibility (seeds, commits, configs saved with each run), and cost control.

**Done when:** your own rough+backlash policy walks in `play` and you know its cost and wall time. Bonus: run 2–3 seeds in parallel on cheaper GPUs and compare the variance.

---

## Phase 5 — Sim-to-real readiness, entirely in sim (local, ~1 week)

**Goal:** make sure the policy would survive deployment before any hardware is involved.

**Exercises:**
1. **Eval harness** (`scripts/eval.py`): for a given checkpoint, sweep friction, pushes, mass, IMU lag and backlash beyond the training ranges. Report velocity-tracking error, fall rate, and joint-limit hits as a table or plot. Compare the pretrained checkpoint with yours.
2. **Deployment-style loop:** take `exported/policy.onnx` and run it with **onnxruntime on CPU** in a 50 Hz loop that builds the 61-value observation by hand from sim state, applies the action, and steps the sim. Hand-building the observation is where most real deployments break. Assert the `obs[1,61] → actions[1,14]` contract that the robot's `robotctl` enforces.
3. **Latency injection:** add 1–3 control steps of delay in that loop and see where the policy fails. This tells you how much margin you have.
4. *(Stretch)* Sim-to-sim: load the Microduck MJCF from `pollen-robotics/microduck_rl` into plain MuJoCo and run your ONNX policy there. A second physics engine is a good robustness test.

**Done when:** `docs/robustness-report.md` lists the failure modes, with numbers.

---

## Phase 6 — Obstacle avoidance: hierarchical navigation (local first, then Runpod, ~1–2 weeks)

**Goal:** train a navigation policy that steers the frozen walker using an 8×8 ToF depth sensor.

**Concepts:** a hierarchical policy (nav outputs velocity commands at 50 Hz, the frozen walker outputs joint targets), asymmetric actor-critic, and a raycast sensor simulation of the VL53L5CX (8×8 grid, 15 Hz, 45° FOV, 0.12–4 m range).

**Do:**
1. Check out the `exp/microduck` branch of IsaacLab in a **separate worktree**, so your Phase 1–5 setup stays intact.
2. Read `contrib/microduck_obstacle/{obstacle_avoidance_env_cfg.py, sensors.py, mdp/}`. Write down the actor and critic observations, the reward terms, and the obstacle layout generator (SimReady props, cones, barriers, mirrored and staggered rows).
3. **Sensor visualizer** (local): render the 8×8 depth grid as a live heatmap next to the viewer. Check the sensor mount pitch/height randomization and the floor-edge artifacts.
4. **Local smoke train:** `--num_envs 256 --max_iterations 200`, only to check that the pipeline runs end to end.
5. **Cloud train** (H100 or L40S):
   ```bash
   uv run isaaclab train --task IsaacContrib-ObstacleAvoidance-Flat-MicroDuck --rl_library rsl_rl \
     --num_envs 4096 --max_iterations 3000 --seed 42 --device cuda:0 --visualizer none presets=backlash
   ```
   (The blog's full run uses 16384 envs × 1500 iterations.) The walker checkpoint must match the one you deploy. Try plugging in **your own** Phase 4 walker as an exercise.
6. **Ablations:** turn off ToF noise and dropouts, then turn off the clearance-gated "go around" reward. Measure the collision and arrival rates with your eval harness, extended to navigation.

**Done when:** you have a play video of the duck threading obstacles and a table of success, collision and timeout rates, for the baseline and for each ablation.

---

## Phase 7 — Capstone: make it yours (local + Runpod, open-ended)

Pick one or two:
- A **new behavior**: a backwards scoot, a bow, or head-tracking while walking. Change the commands and rewards and keep the 61→14 contract, so the policy stays deployable. Community examples are on HF (`RemiFabre/microduck-flamingo-cycle` and others).
- A **new terrain or curriculum**: steeper slopes, stepping stones.
- **Nav upgrade**: a goal-conditioned nav policy, or distilling the asymmetric critic's information into a recurrent student.
- A **language layer**, the System-2/System-1 split: an LLM or VLM runs on the **laptop** at about 1 Hz and turns instructions like "walk to the wall, then turn around" into velocity commands, or into a choice of skill, for the frozen Phase 6 nav policy or Phase 4 walker. The robot-side 61→14 policy stays the same. Expose the commands as a small set of tools (`set_velocity`, `stop`, `turn(deg)`, `switch_policy(name)`) and feed the model a text summary of state (heading, ToF minimum distance, fall flag). Try it in sim first, by driving `play` through the same command interface `nav_pad.py` uses. Measure instruction success rate and command latency. Why no VLA: a VLA can't run on the robot at 50 Hz, Microduck has no camera, and there's no teleop data to train one. Keep the large model off-board and slow, and keep the RL policies on-board and fast.
- **Submit to Microduck Arena** (HF Space `pollen-robotics/microduck-arena`; limits: 61 obs, 14 actions, ≤64 MiB ONNX). Read their `train-a-policy.md` first.

**Done when:** a short write-up and video exist and the policy is published to the HF Hub.

---

## Phase 8 — (Optional) Real-world deployment

Only start this once Phase 5's robustness report looks healthy. It needs a Microduck from Pollen Robotics.

1. Read the Pollen Microduck cheatsheet (`pollen-robotics/microduck/docs/robot/cheatsheet.md`): `robotd`, `robotctl`, gamepad controls, `impact_guard`, pickup detection.
2. Run a stock policy first (`sudo robotctl policy update`) to get a hardware baseline.
3. Deploy your walker **with the robot on its stand**:
   ```bash
   scp exported/policy.onnx microduck@ROBOT_HOST:/home/microduck/my_walking.onnx
   ssh microduck@ROBOT_HOST
   sudo robotctl policy load walk /home/microduck/my_walking.onnx
   robotctl monitor          # watch the control-loop Hz and health
   sudo robotctl policy reset walk   # revert
   ```
4. Navigation: `scripts/deploy/microduck_tof_nav/nav_pad.py` runs on the **laptop** and sends commands to the walker. Run `--dry-run --seconds 30` first, then supervised runs with the 0.15 m/s cap.
5. Log every run: policy hash, `impact_guard` setting, surface, and the outcome. Compare against your sim robustness report and close the loop by feeding the gaps back into DR (Phase 5).

---

## Suggested repo layout
```
microduck-playground/
  PLAN.md  NOTES.md (pinned commits, env quirks)
  external/IsaacLab/         # git clone (main) + worktree for exp/microduck
  scripts/                   # obs inspector, eval harness, onnx loop, tof viz
  cloud/                     # Dockerfile, runpod startup script, sync helpers
  experiments/log.md         # one row per run
  docs/                      # task-anatomy, robustness-report, nav-results
  media/                     # videos/gifs
```

## Open questions to settle as you go
- The exact Isaac Lab commit and Newton version that both blogs used (neither states an Isaac Sim version).
- The real per-GPU throughput for the rough task, which you'll measure in Phase 4 to replace the guessed time budgets.
- Whether the `exp/microduck` branch has been merged into `main` by the time you reach Phase 6.
