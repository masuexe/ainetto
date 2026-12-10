# AINetto — Tactical Grid-Card Combat RL & Attention X-Ray Studio

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Attention%20X--Ray%20Studio-38bdf8?style=for-the-badge)](https://masuexe.github.io/ainetto/)
[![License: MPL-2.0](https://img.shields.io/badge/License-MPL--2.0-a78bfa?style=for-the-badge)](LICENSE)

**AINetto** trains a compact **1.16M-parameter Set-Transformer + GRU reinforcement learning agent** on a **single consumer laptop GPU (NVIDIA RTX 4060, 8 GB VRAM)** to play fast-paced 60 FPS hybrid real-time / turn-based grid-card combat (EXE6 ruleset), paired with a **zero-ROM, browser-based Attention X-Ray Studio** so anyone can inspect what the neural policy is attending to, why it picks each action, and how it fails under human-like reaction latency.

> **Try it now (no installation, no ROMs, no login):**  
> 👉 **[https://masuexe.github.io/ainetto/](https://masuexe.github.io/ainetto/)**

---

## Why AINetto?

Most game-AI RL repos only ship training logs or require copyrighted ROMs to watch a replay. AINetto solves both:

1. **Consumer-GPU Multi-Stage RL (200M+ Decisions):** Trains directly on `saito_gym`'s headless Rust simulator at **3,500–5,800 decisions/sec** on an 8 GB RTX 4060 Laptop GPU, combining weak-to-strong HP curriculum learning, PFSP self-play league training, lookahead teacher distillation, and 64-chunk gradient accumulation.
2. **Zero-ROM Attention X-Ray Studio:** Exports structured observation tokens, value estimates, action probability distributions, and exact **4-head Transformer pooling attention weights** into compact JSON traces rendered as an abstract 6×3 tactical arena directly in the browser.
3. **Honest Failure-Case & Stress Testing:** Ships concrete failure modes—including 500ms human-latency stress replays, out-of-distribution low-latency drops, and a real custom-screen state-machine trap (`tired → Beast Over`) discovered and fixed between Stage 2 and Stage 3.

---

## Architecture Overview

| Component | Details |
| :--- | :--- |
| **Input Representation** | 8 structured token sets (`general[1]`, `panels[18]`, `objects[48]`, `hand[6]`, `used[1]`, `slots[12]`, `rules[96]`, `forms[12]`) with running normalization + hashed name embeddings. |
| **Spatial Reasoning** | Pre-LayerNorm Multi-Head Transformer (`d=64`, `4 heads`) over active field/hand tokens + 4-head learned Attention Pooling readout. |
| **Delay-Aware Memory** | 256-unit GRU conditioned on `[pooled_summary, previous_action_onehot]` so the agent tracks its own recent presses during reaction latency windows (`delay = 2..30` ticks / `33ms..500ms`). |
| **Hybrid Action Heads** | **Fight Head** (20 joint actions: 5 directions × Chip × Buster), **Custom Screen Pointer Head** (12 chip/button slots + 5 form entries), and **Value Critic**. |
| **Inference Budget** | **1,163,455 parameters** · **~2.22M MACs/decision** · exported to `.safetensors` with parity fixtures (`< 1e-4` PyTorch ↔ Rust float32 agreement). |

---

## Multi-Stage Training & Evaluation Results

All experiments were run on a single **RTX 4060 Laptop GPU (8 GB VRAM)** using [`configs/`](configs/):

| Stage | Config | Scale | Key Finding |
| :--- | :--- | :--- | :--- |
| **Stage 1 (`exe6-base`)** | [`exe6_rtx4060_baseline.toml`](configs/exe6_rtx4060_baseline.toml) | 2,672 updates · **130.7M decisions** | Completed 250 → 1000 HP curriculum; Value Explained Variance **0.909**; >93% league winrate vs `still` / `mover` / `dodger`; **#1 in mirrored Bradley-Terry Arena (Elo 1846.5)** beating all 5 scripted bots including `bot:shooter` (1702.9). |
| **Stage 2 (`exe6-teacher`)** | [`exe6_rtx4060_teacher.toml`](configs/exe6_rtx4060_teacher.toml) | 1,108 updates · **51.6M decisions** | Warm-started from Stage 1 with lookahead teacher distillation (`teacher_rate=0.15`, `teacher=0.30`) and `landed_bonus=0.03`. Achieved **90–100% winrate** across 33ms–500ms latency sweep against the 5 scripted bots. |
| **Stage 3 (`exe6-stage3`)** | [`exe6_rtx4060_stage3.toml`](configs/exe6_rtx4060_stage3.toml) | Ongoing (450+ updates · **22M+ decisions**) | Warm-started from Stage 2 after diagnosing and fixing a `tired → Beast Over` custom-screen trap, upgrading to 64-chunk gradient accumulation (`accumulate=4`) and `judged_cost=0.85` stall penalty. |

### Reaction-Delay Stress Test (5 Scripted Bots, 1000 HP, Hard Greedy Preset)

| Reaction Delay | Stage 1 (`exe6-base@2650`) Winrate | Stage 2 (`exe6-teacher@1100`) Winrate | Observation |
| :---: | :---: | :---: | :--- |
| **33ms** (`2 ticks`, OOD) | 80.0% | 90.0% | Stage 1 was trained on `[6, 30]` ticks and slightly degrades at unseen ultra-low `2`-tick delay; Stage 2 generalizes better. |
| **100ms** (`6 ticks`) | 90.0% | 90.0% | Peak nominal play. |
| **200ms** (`12 ticks`) | 90.0% | 100.0% | Delay-conditioned GRU compensates cleanly for observation lag. |
| **333ms** (`20 ticks`) | 90.0% | 80.0% | Variance spikes against fast linear projectile pressure. |
| **500ms** (`30 ticks`) | 90.0% | 100.0% | Under aggressive `masher` pressure, 500ms lag still induces clear tactical failures (see *Failure Case* replay in the Studio). |

---

## Documented Limitations & Failure Cases

1. **500ms Latency Failure Replay (`trace_failure_delay30.json`):** Forcing the trained Stage 1 policy to decide on 30-tick stale observations causes late dodges and mistimed chip windows against aggressive `masher` pressure. Inspectable frame-by-frame in the Studio.
2. **Custom-Screen `tired → Beast Over` Trap:** Diagnosing Stage 2's plateau against `masher` and `shooter` revealed a custom-screen navigator trap when entering the tired state. Fixing it in Stage 3 unlocked immediate winrate gains against aggressive bots.
3. **Evaluation Sample-Size Variance:** In the fast mirrored duplicate arena (`1 round × 2 mirrored seats` per pair), randomized starting folders introduce noticeable Elo variance (e.g., an undertrained `Smoke@10` checkpoint lucking into high-roll folders). Increasing `--rounds` in [`scripts/refresh_showcase.sh`](scripts/refresh_showcase.sh) tightens confidence intervals.

---

## Pre-Existing Components vs. Work Built for AI OpenBuild

- **Pre-existing components (credited):** [`saito`](https://github.com/masuexe/saito) (MPL-2.0 community fork providing the headless Rust battle simulator `saito_gym`, observation encoder, and base `saito_ai` PPO/league trainer).
- **Built during AI OpenBuild (Nov–Dec 2026):**
  - The `ainetto` single-GPU RTX 4060 training workspace, multi-stage ablation configs (`baseline` → `teacher` → `stage3` + `fastchip`), and unified CLI ([`scripts/ainetto.sh`](scripts/ainetto.sh)).
  - 200M+ decisions of EXE6 policy training, `tired → Beast Over` bug diagnosis, and `.safetensors` + parity fixture exports.
  - Zero-ROM attention & decision trace exporter ([`scripts/export_trace.py`](scripts/export_trace.py)) and TensorBoard / delay-sweep / Bradley-Terry Elo suite ([`scripts/export_metrics.py`](scripts/export_metrics.py), [`scripts/refresh_showcase.sh`](scripts/refresh_showcase.sh)).
  - The zero-dependency **Web Battle & Attention X-Ray Studio** ([`web/`](web/)) deployed via GitHub Actions to GitHub Pages.

---

## Quick Start

```sh
# 1. Verify CUDA GPU, PyTorch, and saito_gym bridge
./scripts/ainetto.sh check

# 2. Launch Stage 1 / Stage 2 / Stage 3 training on RTX 4060
./scripts/ainetto.sh train exe6-base configs/exe6_rtx4060_baseline.toml
./scripts/ainetto.sh train exe6-stage3 configs/exe6_rtx4060_stage3.toml \
  --init-from runs/exe6-teacher/checkpoints/ckpt_0001100.pt

# 3. Export zero-ROM battle trace + attention X-Ray JSON (CPU-safe during training)
./scripts/ainetto.sh trace \
  --ckpt runs/exe6-base/checkpoints/ckpt_0002650.pt \
  --opponent dodger --delay 6 --hp 1000 \
  --out web/public/data/trace_base_dodger.json

# 4. Export TensorBoard curves, delay stress sweep, and mirrored Elo arena
./scripts/ainetto.sh metrics tb --run exe6-base=runs/exe6-base --out web/public/data/metrics_tb.json
./scripts/ainetto.sh metrics delay-sweep --ckpt runs/exe6-base/checkpoints/ckpt_0002650.pt --out web/public/data/delay_sweep.json
./scripts/ainetto.sh metrics arena --ckpt runs/exe6-base/checkpoints/ckpt_0002650.pt --out web/public/data/arena_eval.json

# 5. Preview the Web Attention X-Ray Studio locally
./scripts/ainetto.sh preview 4173
```

## License

Licensed under the [Mozilla Public License 2.0](LICENSE).
