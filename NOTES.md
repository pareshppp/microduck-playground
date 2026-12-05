# Notes

Pinned versions, environment quirks, and decisions. Keep this current.

## Pinned versions

| Thing | Version / commit | Date pinned |
|---|---|---|
| IsaacLab (main) | `d2624ff83cf153ff798bd1474e2fae46a8cdb037` (CI auto version bump, 2026-12-05) | 2026-12-05 |
| IsaacLab (exp/microduck) | _TBD in Phase 6_ | |
| Newton | 1.9.0.dev0 @ `838ddf544927333559af894dfba0edb1a9efba04` (from IsaacLab pyproject) | 2026-12-05 |
| Warp / torch | warp-lang 1.20.0, torch 2.11.0+cu130 | 2026-12-05 |
| Isaac Sim | 6.2.0.0, **not installed** (optional `isaacsim` extra; not needed for Newton-only MicroDuck) | 2026-12-05 |
| Pretrained walker | `IsaacContrib-Velocity-Rough-MicroDuck_backlash_newtonmjwarp_none_rsl_rl.pt` (4.8 MB) from omniverse-content-production S3, Isaac 6.2 path | 2026-12-05 |
| uv | 0.13.13 | 2026-12-05 |
| git | 2.43.0 | 2026-12-05 |
| Python (system) | 3.12.3 | 2026-12-05 |

## Phase 0 — Local machine (checked 2026-12-05)

| Item | Value | Notes |
|---|---|---|
| GPU | RTX 4060 Laptop, 8188 MiB | Driver 580.88 (Windows) / 580.65.05 (WSL), CUDA 13.0 |
| Host RAM | 31.1 GB | So WSL's default cap is ~15.5 GB |
| WSL RAM | 19 GiB total after `.wslconfig` change (was 15 GiB) | Idle use was 9.4 GiB, mostly VS Code server `node` processes; 2.5 GiB right after restart |
| WSL swap | 16 GiB (was 4 GiB) | |
| CPU threads | 24 | |
| Disk (`/`) | 486 GB free of 1007 GB | |
| WSLg | Present (`DISPLAY=:0`, `WAYLAND_DISPLAY=wayland-0`) | `/usr/lib/wsl/lib` has the d3d12 + CUDA libs |
| `.wslconfig` | `networkingMode=mirrored`, custom kernel, `memory=20GB`, `swap=16GB` (added 2026-12-05; backup at `.wslconfig.bak`) | Path: `C:\Users\pares\.wslconfig` |
| Installed | mesa-utils (Mesa 25.2.8), git-lfs 3.4.1, uv 0.13.13 | `runpodctl` deferred to Phase 4 |
| OpenGL | **Defaults to llvmpipe (software).** Fixed with `source env.sh` → `D3D12 (NVIDIA GeForce RTX 4060 Laptop GPU)`, GL 4.6, accelerated | Hybrid laptop with an AMD Radeon 890M iGPU: `GALLIUM_DRIVER=d3d12` alone picks the AMD; also set `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` |

**The plan's `memory=13GB` is wrong for this machine.** The host has 31 GB, so 13 GB would *lower* the cap. Use `memory=20GB` and `swap=16GB` instead. That leaves ~11 GB for Windows.

## Phase 0 — Runpod (read 2026-12-05)

- Balance: **$14.75 prepaid**. No pods, no network volumes yet.
- Prices from `list-gpu-types` (POD, CUDA ≥ 12.8), per hour:

| GPU | VRAM | Secure | Community | Stock | Data centers with stock |
|---|---|---|---|---|---|
| RTX 4090 | 24 GB | $0.89 | $0.34 | LOW | EU-RO-1, EUR-NO-1 (CUDA 13.2 hosts only) |
| A40 | 48 GB | $0.59 | $0.35 | MEDIUM | CA-MTL-1, EU-SE-1 |
| L40S | 48 GB | $1.09 | $0.79 | LOW | EU-NL-1, EUR-IS-1, US-TX-4 |
| A100 SXM 80GB | 80 GB | $2.19 | $1.39 | HIGH | EU-RO-1, EUR-IS-1, US-KS-2, US-MD-1, US-MO-1, US-WA-1 |
| H100 SXM | 80 GB | $4.39 | $2.69 | HIGH | 12 DCs incl. EUR-IS-1, US-MO-1, US-NE-1 |
| L4 | 24 GB | $0.69 | $0.44 | LOW | EU-RO-1, EUR-IS-1, EUR-IS-2, US-MO-2 |

**Decisions:**
- **Network volume data center: EUR-IS-1.** It has L40S, A100 SXM and H100 stock, which covers Phase 4 (L40S) and Phase 6 (H100). A network volume only mounts on pods in its own data center. EU-RO-1 is the fallback if you want the 4090.
- **A40 at $0.59 secure is worth benchmarking** against L40S/4090 in the Phase 4 smoke test. It may be the best value for 4096 envs.
- **Budget:** $14.75 is ~13 h of L40S secure, or ~25 h of A40. That's enough for the Phase 4 smoke test and one ~10k-iteration run, not for Phase 6 too. Top up before Phase 4 step 3.
- Don't create the network volume until Phase 4. It bills while idle (storage), and nothing needs it before then.

## Phase 1 — Setup and first look (2026-12-05)

- Cloned with `--filter=blob:none` (partial clone, fast; blobs fetched on demand). Install: `uv sync --frozen`, 3 min.
- `list_envs --keyword MicroDuck`: 2 tasks, `IsaacContrib-Velocity-{Flat,Rough}-MicroDuck`, each with `(defaults)` and `presets=backlash`, rsl_rl only.
- First `play` took 4.5 min, almost all of it one-time Warp kernel compilation (cached in `~/.cache/warp/1.20.0`). Later runs take ~45 s.
- `--checkpoint pretrained` downloads to `external/IsaacLab/.pretrained_checkpoints/rsl_rl/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/`, and play exports `exported/policy.{pt,onnx,onnx.data}` there.
- **Camera:** the MicroDuck config pins the camera at world `(0.8,0.8,0.4)`, so in `play` the robots are specks. `scripts/play_follow.py` swaps in a `TrackingCameraCfg(track_path="robot")` without touching IsaacLab. To record *from that camera*, pass `--video viz:newton:tracking`. Plain `--video newton` ignores tracking cameras.
- `--video` needs the moviepy extra: `uv run --extra video ...`.
- Video length is in env steps at 50 Hz, so `--video_length 500` = 10 s.
- Interactive viewer: `--viz newton` opens on WSLg with `source env.sh`. Expected harmless warnings: `Warp CUDA error 304 ... CUDA/OpenGL interop not available` (falls back to copies, a WSL limitation), `Could not get an MSAA window config`, `Actuator groups cover 14 joints; expected 28`.

**Phase 1 command (from `external/IsaacLab`):**
```bash
source ../../env.sh
uv run --extra video python ../../scripts/play_follow.py \
  --task IsaacContrib-Velocity-Rough-MicroDuck --rl_library rsl_rl \
  --checkpoint pretrained --num_envs 4 --viz none \
  --video viz:newton:tracking --video_length 500 presets=backlash
```
Result: `media/phase1_pretrained_rough_backlash_follow.mp4` (10 s, 1080p, 50 fps). The duck walks steps and rough patches.
