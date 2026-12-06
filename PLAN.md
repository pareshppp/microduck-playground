# Microduck Playground — Phased Learn-by-Doing Plan

Sources:
- [Train in Simulation, Deploy on a Real Robot: Microduck with Isaac Lab 3.0](https://huggingface.co/blog/nvidia/microduck-isaac-lab-sim-to-real) (the "walking blog" below)
- [Microduck Obstacle Avoidance](https://huggingface.co/blog/nvidia/microduck-obstacle-avoidance) (the "nav blog" below)

**Guiding principle:** simulation first. Every phase ends with something you ran, measured, and wrote down. Real hardware is an optional parallel track (see **Hardware track** near the end).

## Status (updated 2026-12-06)

| Phase | Status | Evidence / next step |
|---|---|---|
| 0. Compute budget | ✅ Done (2026-12-05) | Local machine and Runpod findings in `NOTES.md`; `.wslconfig` raised to 20 GB / 16 GB swap; network volume DC chosen (EUR-IS-1), creation deferred to Phase 4 |
| 1. Setup and first look | ✅ Done (2026-12-05) | IsaacLab pinned at `d2624ff83`; `media/phase1_pretrained_rough_backlash_follow.mp4`; `scripts/play_follow.py` |
| 2. Task anatomy | ⏭️ Next | `docs/task-anatomy.md`, `docs/anatomy.json` and the explorer not started |
| 3. Small local training | ⬜ Not started | `experiments/log.md` has no runs |
| 4. Cloud full-scale walker | ⬜ Not started | Top up Runpod balance ($14.75) before step 3 |
| 5. Sim-to-real readiness | ⬜ Not started | |
| 6. Obstacle avoidance | ⬜ Not started | |
| 7. New duck skills | ⬜ Not started | |
| 8. Language layer | ⬜ Not started | |
| 9. Beak loco-manipulation | ⬜ Not started | |
| 10. Humanoids (stretch) | ⬜ Not started | |
| 11. Other directions | — Ideas only | |
| Hardware track | ⬜ No robot yet | |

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

## Phase 2 — Anatomy of the walking task (local, ~3–4 evenings)

**Goal:** be able to explain every observation, action, reward and termination without looking at the code.

**Read:** `source/isaaclab_tasks/isaaclab_tasks/contrib/microduck/{flat_env_cfg.py, rough_env_cfg.py, agents/rsl_rl_ppo_cfg.py}` and `isaaclab_assets/robots/microduck*`.

**Approach:** each exercise produces data and a view in a small **anatomy explorer** local webapp (in `tools/anatomy-explorer/`, served from your machine), and you write a note on each entry as you go. The notes are the real test: if you can't write one, you don't understand that piece yet. Every value comes from the real config through `docs/anatomy.json`, never typed by hand, so the explorer can't drift from the code. Scripts go in `scripts/`.

**Steps:**
1. **Config dump and observations.** Write the obs inspector: step the env with zero actions and print each observation term with its slice. Check that the actor sees **61** values (IMU 6 + joint pos 14 + joint vel 14 + last action 14 + velocity command 3 + head command 4 + body command 6) and the critic sees **76**. In the same pass, dump the **whole** resolved config to `docs/anatomy.json`. Make the dump script take `--task`, so it also works on the Rough, nav and G1 tasks later (Phases 6, 7 and 10 reuse it). The dump covers: obs terms with slices, noise and scale; reward terms and weights; curricula; DR events and ranges. Settle the JSON format now, so later steps only add views.
   → *Explorer:* bare app plus the **observation map**: the 61 actor and 76 critic values as labelled slices; click one to see its term, noise and scale, and which values only the critic gets.
2. **Timing.** Confirm `sim.dt=0.005 × decimation=4` gives a **50 Hz** policy rate, and work out what that means for the 20 s episode.
   → *Explorer:* a header with policy rate, episode length and steps per episode.
3. **Rewards.** Go through each reward term's weight and what behavior it shapes (velocity tracking +4, air_time +3, foot_clearance −2, and so on), and which terms have curricula.
   → *Explorer:* sortable **reward table**, then the **curriculum timeline**: an iteration slider showing which weights are active when. It shows why a 1500-iteration Phase 3 run never reaches the late stages (500–7000).
4. **Domain randomization.** List every randomization (friction 0.7–1.3, encoder bias, mass/COM, BAM friction/armature, pushes, the misaligned and lagged IMU) and the real-world effect each stands in for.
   → *Explorer:* grouped **DR table**, plus DR ranges on the curriculum timeline.
5. **Backlash.** Read the BAM servo model docs and explain in your own words why the joint position observation reads servo angle plus play.
   → *Explorer:* no new view; add the explanation to the joint-position slices in the observation map.
6. *(Optional)* **Live observation trace.** Record a short rollout and plot the 61 values over time next to the sim video (a push showing up in the IMU, backlash in the joint positions).
7. **Write-up.** Generate `docs/task-anatomy.md` from `docs/anatomy.json` and your notes, so the doc and the explorer can't disagree.

Skip reward-weight sliders that "predict" the resulting gait. The real answer needs a training run, which is Phase 3's job.

The explorer grows in later phases (5, 6, 8, 10) as one local app with reusable views. Add each view when its phase arrives, not ahead of time, and keep the same rule: every view reads files that scripts produce.

**Done when:** `docs/task-anatomy.md` exists with the observation, timing, reward, curriculum and DR tables, and the explorer runs locally and reads everything from `docs/anatomy.json`.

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

**Explorer view: sweep heatmaps.** Fall rate and tracking error over 2D DR grids (friction × push strength, IMU lag × backlash), read from sweep result files. Phase 9's payload × head-pose sweep reuses it.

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

**Explorer view: episode replay.** A top-down path, the 8×8 ToF grid, and commanded vs actual velocity on one time scrubber, read from recorded episodes. Use it to answer "why did it hit that wall". Phases 7 and 9 reuse it.

**Done when:** you have a play video of the duck threading obstacles and a table of success, collision and timeout rates, for the baseline and for each ablation.

---

## Phase 7 — Make it yours: new duck skills (local + Runpod, open-ended)

Pick one or two:
- A **new behavior**: a backwards scoot, a bow, or head-tracking while walking. Change the commands and rewards and keep the 61→14 contract, so the policy stays deployable. Community examples are on HF (`RemiFabre/microduck-flamingo-cycle` and others).
- A **new terrain or curriculum**: steeper slopes, stepping stones.
- **Nav upgrade**: a goal-conditioned nav policy, or distilling the asymmetric critic's information into a recurrent student.
- **Submit to Microduck Arena** (HF Space `pollen-robotics/microduck-arena`; limits: 61 obs, 14 actions, ≤64 MiB ONNX). Read their `train-a-policy.md` first.

**Done when:** a short write-up and video exist and the policy is published to the HF Hub.

---

## Phase 8 — Language layer: System 2 on top of the RL policies (local, ~1 week)

**Goal:** an LLM or VLM on the **laptop** turns plain-language instructions into commands for the frozen RL policies. The robot-side 61→14 policy stays the same.

**Concepts:** the System-2/System-1 split. The large model runs off-board and slow (about 1 Hz) and decides *what* to do. The RL policies run on-board and fast (50 Hz) and decide *how* to move. The interface between them is the hand-designed command space: velocity, head and body commands, or a choice of skill.

Why no VLA as the controller: a VLA can't run on the robot's RK3566 at 50 Hz, and there's no teleop data to train one. The robot does have a wide-angle front camera, so a VLM on the laptop can use streamed camera frames as part of its input.

**Do:**
1. Expose the commands as a small set of tools: `set_velocity`, `stop`, `turn(deg)`, `switch_policy(name)`.
2. Feed the model a text summary of state each step: heading, ToF minimum distance, fall flag.
3. Drive `play` (Phase 4 walker or Phase 6 nav policy) through the same command interface `nav_pad.py` uses, with instructions like "walk to the wall, then turn around".
4. *(Optional)* Add simulated camera frames and swap the LLM for a VLM.

**Explorer view: instruction trace.** For each test instruction: instruction → tool calls → state summary → outcome, with per-step latency, read from trace logs of the eval set.

**Done when:** a set of 10–20 test instructions has a measured success rate and command latency, with a video of the duck following a multi-step instruction.

---

## Phase 9 — MicroDuck beak loco-manipulation (sim first, local, open-ended)

**Goal:** learn how manipulation couples with balance, using the robot's real beak, camera and ToF. Everything here maps to hardware that exists, so it can later run on a real Microduck (Hardware track H3).

**Concepts:** three levels of coupling.
- **Level 0, decoupled:** walk, stop, manipulate.
- **Level 1, whole-body controller (WBC):** one RL policy takes base velocity **plus** manipulator targets and balances while tracking both. This is the main pattern in current humanoid research (OmniH2O, HOVER, ExBody).
- **Level 2, end-to-end whole-body VLA:** a research frontier, limited by data. It still usually keeps an RL balance layer underneath.

Rule of thumb: put the hand-designed interface where the physics forces a fast loop, and learn end-to-end above it. Adding a manipulator widens the interface (velocity → velocity + manipulator targets); it doesn't remove it.

**The duck already has a Level 1 interface.** The beak is a 1-DoF gripper at the end of the 4-DoF neck and head chain. The walker takes a 4-value head command and a 6-value body command, so it's already a tiny WBC with the head as the manipulator. The real robot has a 15th motor, the mouth servo, which the sim doesn't model (see the docstring in `isaaclab_assets/robots/microduck.py`). Grasping is an advertised feature, but no payload figure is confirmed, so plan for light objects.

**Steps:**
1. **Model the beak.** Add the mouth joint and actuator to the asset, and give the jaw a soft contact or friction model good enough to hold small light objects. Retrain the walker with the mouth joint present and its action held fixed. Check that tracking doesn't get worse.
2. **Make the walker carry things (Level 1).** Randomize an extra mass at the beak during walker training, so the policy learns to balance with a load in its mouth while tracking head and body commands. Sweep payload mass and head pose and measure tracking error and fall rate. The 61→14 contract stays intact if the mouth is driven by a separate controller, so this walker can still go to the Arena.
3. **Pick, carry, place.** Train or script a policy on top that outputs base velocity, head pose and mouth open/close. Task: walk to a small object, bow, pick it up, carry it, drop it in a target zone. Start Level 0 (stop before bowing), then try picking without fully stopping. Measure pick success, drops while walking, and falls during the bow.
4. **Perception with the real sensors.** Model the wide-angle RGB front camera and the 8×8 ToF (the camera isn't a depth sensor; the ToF is the only depth source). Check where the camera is mounted before modelling it. If it's on the head, note the coupling: the beak and the camera move together, so looking and grasping compete.
5. *(Optional)* **VLM on top.** Extend the Phase 8 language layer: a VLM on the laptop gets streamed camera frames and issues "go to the red block, pick it up" as velocity, head and mouth commands.

**Done when:** `docs/duck-loco-manip.md` has the payload sweep, the pick-and-place metrics and the perception notes, with a video of the duck picking up and carrying an object.

---

## Phase 10 — (Stretch) Humanoids with whole-body control, sim only (local + Runpod, open-ended)

**Goal:** take the Phase 9 ideas to full-size humanoids with arms, and learn the real-scale stack: an RL whole-body controller at the bottom, a manipulation policy in the middle, a planner on top. No hardware needed.

**What arms add over the beak:** manipulation without moving the camera, reach without bowing (table height), two arms working together, and a wider WBC interface (velocity plus per-arm or end-effector targets). That's why arms are studied here on a real robot model instead of being bolted onto the duck.

**Registered at the pinned commit `d2624ff83`:**
- Locomotion: `Isaac-Velocity-{Flat,Rough}-{G1,H1,H2}`, `Isaac-Velocity-Rough-G1-29DoF`, `IsaacContrib-Velocity-{Flat,Rough}-Digit`, `IsaacContrib-Velocity-Rough-Asimov1`, `Isaac-Velocity-*-Cassie`. Disney's closed-loop DR Legs biped is under `contrib/dr_legs`.
- Whole-body and loco-manipulation: `Isaac-Motion-Tracking-G1`, `IsaacContrib-Tracking-LocoManip-Digit`, `IsaacContrib-PickPlace-Locomanipulation-G1-Abs`, `IsaacContrib-Humanoid-AMP-{Walk,Run,Dance}-Direct`.
- Arm-only, a bridge to SO-101 work: the `contrib/stack/config/so101` cube-stack tasks.

**Steps:**
1. Train G1 flat locomotion locally (1024–2048 envs). Compare its config with MicroDuck's: rewards, DR, observations. What changes with scale?
2. Train `Isaac-Motion-Tracking-G1` on Runpod and read how it conditions on reference motion. This is the WBC interface in practice. Compare it with the duck's head and body command interface from Phase 9.
3. Read and run `IsaacContrib-PickPlace-Locomanipulation-G1-Abs`. Write down which layer is RL, which is IK or scripted, and what the interface between them is.
4. Probe the WBC: command arm motions (fast swings, reaching far forward, carrying a mass) while walking, and measure tracking error and fall rate. Compare with the duck's payload sweep from Phase 9.
5. *(Stretch)* Drive the G1 WBC from the Phase 8 language layer.

**Hardware, if ever:** LeRobot Humanoid (open, ~$2,500 in parts, legs only so far, trains in MJLab) or HopeJR. Check their status before planning around either.

**Explorer view: anatomy diff.** Run the Phase 2 dump with `--task` on G1 and show it side by side with MicroDuck (observations, rewards, DR, rates). This is step 1's comparison, nearly free.

**Done when:** `docs/loco-manip.md` compares the duck stack and the G1 stack (layers, rates, interfaces, what's learned vs hand-designed), with a video of the G1 WBC tracking arm targets while walking.

---

## Phase 11 — (Optional) Other directions (ideas, not scheduled)

### Drones and aerial manipulation
**Idea:** the drone flight controller is the drone's System 1, the same stabilizing role as the duck walker or WBC. It's a fast on-board loop under a small command interface (attitude, velocity or position setpoints).

**What's different, and worth learning:**
- **Rates:** rate and attitude loops run at 1–8 kHz, against the walker's 50 Hz.
- **Classical vs. learned:** flight controllers are mostly classical (cascaded PID, MPC) because quadrotor dynamics are simple and well modeled. Legs need RL because contacts and backlash are hard to model. Even RL racing drones (Swift, 2023) output body rates and thrust to a conventional low-level controller, so RL moves up a level and doesn't replace it.
- **Arm or gripper on a drone:** moving the arm shifts the centre of mass and creates reaction torques. Options: treat the arm as a disturbance the flight controller rejects, or run a whole-body MPC over drone plus arm (the counterpart of the Level 1 WBC).
- **Contact:** a drone can't brace against the ground, so every push has to be countered with thrust. Hence "perch, then manipulate" (the counterpart of Level 0). Payload limits push toward simple grippers, like the duck's beak.

**Starting points in the pinned IsaacLab:** the `quadcopter` asset and `IsaacContrib-Navigation-3DObstacles-ARL-Robot-1` (`contrib/drone_arl`).

**Possible exercises:**
1. Train the ARL drone nav task and compare its observations and actions with MicroDuck nav (Phase 6): what's the low-level interface in each?
2. Write a simple cascaded PID attitude controller for the quadcopter, then train RL to output body rates on top of it. Compare with RL straight to motor thrusts.
3. *(Stretch)* Attach a light 2-DoF arm to the quadcopter, measure the disturbance on hover, and add compensation.

### Quadrupeds (weekend side quest)
Train `Isaac-Velocity-Rough-UnitreeGo2` once to feel how much more forgiving four legs are than two. Compare its reward and DR config with MicroDuck's. Quadruped locomotion is close to solved, and no quadruped-with-arm task is registered, so loco-manipulation there means authoring your own environment.

---

## Hardware track — (Optional) Real Microduck

Runs alongside the sim phases, not after them. Each checkpoint has a sim prerequisite. It needs a Microduck from Pollen Robotics (shipping planned before Christmas 2026).

**Before any checkpoint:** read the Pollen Microduck cheatsheet (`pollen-robotics/microduck/docs/robot/cheatsheet.md`): `robotd`, `robotctl`, gamepad controls, `impact_guard`, pickup detection. Log every run: policy hash, `impact_guard` setting, surface, and the outcome.

### H0 — Unboxing baseline (any time the robot arrives)
Run the stock policy (`sudo robotctl policy update`) and record a hardware baseline: control-loop Hz in `robotctl monitor`, a walking video, and how it handles a few surfaces. No sim prerequisite.

### H1 — Your walker (after Phase 5)
Only once Phase 5's robustness report looks healthy. Deploy your walker **with the robot on its stand** first:
```bash
scp exported/policy.onnx microduck@ROBOT_HOST:/home/microduck/my_walking.onnx
ssh microduck@ROBOT_HOST
sudo robotctl policy load walk /home/microduck/my_walking.onnx
robotctl monitor          # watch the control-loop Hz and health
sudo robotctl policy reset walk   # revert
```
Compare against your sim robustness report and close the loop by feeding the gaps back into DR (Phase 5).

### H2 — Navigation (after Phase 6)
`scripts/deploy/microduck_tof_nav/nav_pad.py` runs on the **laptop** and sends commands to the walker. Run `--dry-run --seconds 30` first, then supervised runs with the 0.15 m/s cap. Compare success and collision rates with the Phase 6 sim table. The Phase 8 language layer can drive this same interface.

### H3 — Beak (after Phase 9)
Pick and carry light objects on the real robot. Compare pick success, drops while walking and falls during the bow with the Phase 9 sim metrics. Find out the real beak payload and feed it back into the Phase 9 payload randomization.

---

## Suggested repo layout
```
microduck-playground/
  PLAN.md  NOTES.md (pinned commits, env quirks)
  external/IsaacLab/         # git clone (main) + worktree for exp/microduck
  scripts/                   # obs inspector, eval harness, onnx loop, tof viz
  tools/anatomy-explorer/    # local webapp reading docs/anatomy.json (Phase 2)
  cloud/                     # Dockerfile, runpod startup script, sync helpers
  experiments/log.md         # one row per run
  docs/                      # task-anatomy, robustness-report, nav-results
  media/                     # videos/gifs
```

## Open questions to settle as you go
- The exact Isaac Lab commit and Newton version that both blogs used (neither states an Isaac Sim version).
- The real per-GPU throughput for the rough task, which you'll measure in Phase 4 to replace the guessed time budgets.
- Whether the `exp/microduck` branch has been merged into `main` by the time you reach Phase 6.
