#!/usr/bin/env python3
"""Export a zero-ROM interactive battle trace + Transformer attention X-Ray JSON from a saito_ai checkpoint.

Runs purely on saito_gym's headless observation buffers and the trained PyTorch network (no game ROMs
or copyrighted assets). Defaults to CPU inference so it can run safely alongside active GPU training.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from saito_ai.config import LEVELS, EnvConfig, Level, config_from_dict
from saito_ai.envs import PoolView, make_pool, pool_spec, read_round_stats
from saito_ai.evaluate import Player, bot_player, load_player
from saito_ai.model import (
    Model,
    budget_report,
    mask_logits,
    masked_softmax,
    previous_action,
    previous_width,
    select,
)
from saito_ai.spec import parse_spec

SCRIPTED_BOTS = {"still", "mover", "masher", "shooter", "dodger"}
DIRS = ["HOLD", "UP", "DOWN", "FWD", "BACK"]
ELEMENTS = ["Null", "Fire", "Aqua", "Elec", "Wood", "Plus"]
CHIP_CLASSES = ["Std", "Mega", "Giga", "Spec", "PA"]
CODES = [chr(ord("A") + i) for i in range(26)] + ["*"]


def fight_action_label(action: int) -> str:
    d = DIRS[action // 4] if 0 <= action < 20 else f"A{action}"
    bits = []
    if action & 2:
        bits.append("CHIP")
    if action & 1:
        bits.append("BUSTER")
    if not bits:
        return d
    return f"{d}+{'+'.join(bits)}" if d != "HOLD" else "+".join(bits)


def screen_action_label(action: int, n_slots: int) -> str:
    if action == 10:
        return "OK"
    if action == 11:
        return "SPECIAL"
    if action < n_slots:
        return f"CHIP_{action + 1}"
    return f"FORM_{action - n_slots + 1}"


def field_offsets(raw_spec: dict[str, Any], set_name: str) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    at = 0
    for name, width in raw_spec["sets"][set_name]["features"]:
        out[name] = (at, width)
        at += width
    return out


def fingerprint_offsets(raw_spec: dict[str, Any]) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    at = 0
    for name, width in raw_spec["fingerprint_features"]:
        out[name] = (at, width)
        at += width
    return out


@torch.no_grad()
def forward_with_attention(
    model: Model,
    obs: dict[str, Any],
    h: torch.Tensor,
    prev: torch.Tensor,
) -> dict[str, Any]:
    """Run one unpacked decision step and return logits, value, next hidden state, and pooling attention."""
    was_pack = model.pack
    model.pack = False
    try:
        sets = model.spec.sets
        toks, masks, tmasks = [], [], []
        ranges: dict[str, tuple[int, int]] = {}
        single_at: list[int] = []
        slot_at = 0
        at = 0
        for s in sets:
            x, ids, m = obs["x"][s.name], obs["ids"][s.name], obs["mask"][s.name]
            t = model.enc[s.name](x)
            if s.ids:
                e = model.names(ids) * (ids != 0).unsqueeze(-1)
                t = t + e.sum(-2)
            toks.append(t * m.unsqueeze(-1))
            masks.append(m)
            tmasks.append(m if s.name not in model.cfg.pool_only else torch.zeros_like(m))
            ranges[s.name] = (at, at + s.count)
            if s.count == 1:
                single_at.append(at)
            if s.name == model.cfg.pointer_set:
                slot_at = at
            at += s.count

        t_all = torch.cat(toks, 1)  # [N, T, d]
        mask_all = torch.cat(masks, 1)  # [N, T]
        if model.blocks:
            t_all = model._transform(t_all, torch.cat(tmasks, 1))
        t_all = model.ln_f(t_all)

        # Multi-head attention pooling weights over all present tokens: [N, T, P]
        pool_w = masked_softmax(model.pool_score(t_all), mask_all.unsqueeze(-1), 1)
        pooled = torch.einsum("ntp,ntd->npd", pool_w, t_all).flatten(1)
        direct = [t_all[:, i] * mask_all[:, i : i + 1] for i in single_at]
        z = F.relu(model.pool_out(torch.cat([pooled, *direct], 1)))

        sl = slice(slot_at, slot_at + model.n_slots)
        slot_tok = t_all[:, sl]
        slot_present = mask_all[:, sl]

        _, h_next = model.gru(model.gru_input(z, prev).unsqueeze(1), h.unsqueeze(0).contiguous())
        h_next = h_next[0]
        fight_raw, screen_raw, value = model.heads(h_next, z, slot_tok, slot_present)

        # Average attention across pooling heads: [N, T]
        attn_mean = pool_w.mean(dim=-1)
        return {
            "fight_raw": fight_raw,
            "screen_raw": screen_raw,
            "value": value,
            "h_next": h_next,
            "attn_mean": attn_mean,
            "ranges": ranges,
        }
    finally:
        model.pack = was_pack


def r3(x: float) -> float:
    return round(float(x), 3)


def r4(x: float) -> float:
    return round(float(x), 4)


def decode_chip_token(row: np.ndarray, chip_off: dict[str, tuple[int, int]], fp_off: dict[str, tuple[int, int]]) -> dict[str, Any]:
    facts = chip_off["facts"][0]
    elem_idx = int(np.argmax(row[facts : facts + 6]))
    cls_idx = int(np.argmax(row[facts + 6 : facts + 11]))
    code_vec = row[facts + 11 : facts + 38]
    code = CODES[int(np.argmax(code_vec))] if code_vec.max() > 0.5 else "-"
    # Offsets inside facts: 6+5+27+4+8+3+8+6+5+9 = 81
    damage = int(round(float(row[facts + 81]) * 400.0))
    mb = int(round(float(row[facts + 82]) * 100.0))

    fp_start = chip_off["fingerprint"][0]
    pos_start = fp_start + fp_off["positions"][0]
    # 9 target cells: 3 columns ahead (1..3) x 3 rows (above, level, below)
    fp_hits = [1 if float(row[pos_start + 3 * i]) > 0.5 else 0 for i in range(9)]
    fp_max_dmg = int(round(max(float(row[pos_start + 3 * i + 1]) for i in range(9)) * 400.0))
    user_start = fp_start + fp_off["user"][0]
    heal = int(round(float(row[user_start]) * 400.0))
    barrier = int(round(float(row[user_start + 1]) * 200.0))

    role_start = chip_off["role"][0]
    role_idx = int(np.argmax(row[role_start : role_start + 3]))

    return {
        "elem": ELEMENTS[elem_idx],
        "cls": CHIP_CLASSES[cls_idx],
        "code": code,
        "dmg": damage if damage > 0 else fp_max_dmg,
        "mb": mb,
        "heal": heal,
        "barrier": barrier,
        "fp": fp_hits,
        "role": role_idx,
    }


def decode_frame(
    step_idx: int,
    phase_id: int,
    obs_x: dict[str, np.ndarray],
    obs_m: dict[str, np.ndarray],
    attn_vec: np.ndarray,
    ranges: dict[str, tuple[int, int]],
    offs: dict[str, dict[str, tuple[int, int]]],
    fp_off: dict[str, tuple[int, int]],
    probs: np.ndarray,
    legal: np.ndarray,
    chosen: int,
    value: float,
    n_slots: int,
) -> dict[str, Any]:
    g = obs_x["general"][0]
    go = offs["general"]
    own_hp_i = go["own_hp"][0]
    oth_hp_i = go["other_hp"][0]
    gauge_i = go["gauge"][0]
    turn_i = go["turn"][0]
    time_i = go["battle_time"][0]
    chg_i = go["own_charge"][0]
    cl_i = go["chips_left"][0]
    dly_i = go["delay"][0]

    general = {
        "t": r3(float(g[time_i]) * 60.0),
        "turn": int(round(float(g[turn_i]) * 16.0)),
        "gauge": r3(float(g[gauge_i])),
        "gauge_full": bool(g[gauge_i + 1] > 0.5),
        "own_hp": int(round(float(g[own_hp_i]) * 1000.0)),
        "own_max_hp": int(round(float(g[own_hp_i + 1]) * 1000.0)),
        "other_vis": bool(g[oth_hp_i] > 0.5),
        "other_hp": int(round(float(g[oth_hp_i + 1]) * 1000.0)),
        "other_max_hp": int(round(float(g[oth_hp_i + 2]) * 1000.0)),
        "charge": r3(float(g[chg_i + 6])),
        "hand_left": int(round(float(g[cl_i]) * 6.0)),
        "folder_left": int(round(float(g[cl_i + 1]) * 30.0)),
        "delay": int(round(float(g[dly_i]) * 30.0)),
    }

    # Set-level attention shares (sum to ~1.0)
    set_attn = {
        name: r4(float(attn_vec[lo:hi].sum()))
        for name, (lo, hi) in ranges.items()
    }

    # 18 panels (row-major 3x6, viewer's own side on left cols 0..2).
    # Packed bitmask per panel:
    #   bit 0 (1): own side | bit 1 (2): stolen | bit 2 (4): cracked | bit 3 (8): hole
    #   bit 4 (16): highlight | bit 5 (32): own body | bit 6 (64): enemy body
    #   bit 7 (128): blocker | bit 8 (256): own attack | bit 9 (512): enemy attack
    po = offs["panels"]
    p_lo, p_hi = ranges["panels"]
    panel_attn_raw = attn_vec[p_lo:p_hi]
    pm: list[int] = [0] * 18
    panel_attn_grid = [0.0] * 18

    for idx in range(18):
        if not obs_m["panels"][idx]:
            continue
        row = obs_x["panels"][idx]
        own_i = po["owner"][0]
        st_i = po["state"][0]
        hl_i = po["highlight"][0]
        on_i = po["on_it"][0]
        atk_i = po["attacked"][0]
        recent_own = any(row[atk_i + 2 * k] > 0.5 for k in range(3))
        recent_oth = any(row[atk_i + 2 * k + 1] > 0.5 for k in range(3))
        panel_attn_grid[idx] = float(panel_attn_raw[idx])
        bits = 0
        if row[own_i] > 0.5:
            bits |= 1
        if row[own_i + 2] > 0.5:
            bits |= 2
        if row[st_i] > 0.5:
            bits |= 4
        if row[st_i + 1] < 0.5:
            bits |= 8
        if row[hl_i] > 0.5:
            bits |= 16
        if row[on_i] > 0.5:
            bits |= 32
        if row[on_i + 1] > 0.5:
            bits |= 64
        if row[on_i + 3] > 0.5:
            bits |= 128
        if row[on_i + 5] > 0.5 or recent_own:
            bits |= 256
        if row[on_i + 6] > 0.5 or recent_oth:
            bits |= 512
        pm[idx] = bits

    # Visible objects + accumulate object attention onto their grid panel for combined spatial heatmap
    oo = offs["objects"]
    o_lo, _ = ranges["objects"]
    objects_out = []
    for idx in range(len(obs_m["objects"])):
        if not obs_m["objects"][idx]:
            continue
        row = obs_x["objects"][idx]
        pool_idx = int(np.argmax(row[oo["pool"][0] : oo["pool"][0] + 3]))  # 0=actor, 1=attack, 2=effect
        side_idx = int(np.argmax(row[oo["side"][0] : oo["side"][0] + 3]))  # 0=own, 1=other, 2=neutral
        pl_i = oo["player"][0]
        is_own_p = bool(row[pl_i] > 0.5)
        is_oth_p = bool(row[pl_i + 1] > 0.5)
        pan_i = oo["panel"][0]
        off_i = oo["offset"][0]
        hp_i = oo["hp"][0]
        dmg_i = oo["damage"][0]
        bar_i = oo["barrier"][0]
        col = int(round(float(row[pan_i]) * 7.0)) - 1
        r_y = int(round(float(row[pan_i + 1]) * 4.0)) - 1
        fcol = int(round(float(row[pan_i + 2]) * 7.0)) - 1
        frow = int(round(float(row[pan_i + 3]) * 4.0)) - 1
        oa = float(attn_vec[o_lo + idx])
        if 0 <= col < 6 and 0 <= r_y < 3:
            panel_attn_grid[r_y * 6 + col] += oa
        # Keep actors, players, attacks, and high-attention effects (skip noisy low-attn effects)
        if pool_idx == 2 and not (is_own_p or is_oth_p) and oa < 0.015:
            continue
        objects_out.append(
            {
                "kind": ["actor", "attack", "effect"][pool_idx],
                "side": ["own", "other", "neutral"][side_idx],
                "p": 1 if is_own_p else (2 if is_oth_p else 0),
                "x": col,
                "y": r_y,
                "fx": fcol,
                "fy": frow,
                "dx": r3(float(row[off_i])),
                "dy": r3(float(row[off_i + 1])),
                "hp": int(round(float(row[hp_i + 1]) * 1000.0)) if row[hp_i] > 0.5 else 0,
                "dmg": int(round(float(row[dmg_i]) * 400.0)),
                "bar": 1 if row[bar_i] > 0.5 else 0,
                "a": r4(oa),
            }
        )

    # Normalize combined spatial attention (panels + objects on panels) to [0, 1] for crisp heatmap
    max_pa = max(panel_attn_grid) if panel_attn_grid else 0.0
    heatmap = [r3(v / max_pa) if max_pa > 1e-8 else 0.0 for v in panel_attn_grid]

    # Hand chips
    co = offs["hand"]
    h_lo, _ = ranges["hand"]
    hand_out = []
    for idx in range(len(obs_m["hand"])):
        if not obs_m["hand"][idx]:
            continue
        info = decode_chip_token(obs_x["hand"][idx], co, fp_off)
        info["a"] = r4(float(attn_vec[h_lo + idx]))
        hand_out.append(info)

    # Custom screen slots (only when on screen phase to keep JSON small)
    slots_out = []
    if phase_id == 2:
        so = offs["slots"]
        s_lo, _ = ranges["slots"]
        for idx in range(len(obs_m["slots"])):
            if not obs_m["slots"][idx]:
                continue
            info = decode_chip_token(obs_x["slots"][idx], so, fp_off)
            info["slot"] = idx
            info["a"] = r4(float(attn_vec[s_lo + idx]))
            info["p"] = r4(float(probs[idx])) if idx < len(probs) else 0.0
            info["legal"] = bool(legal[idx]) if idx < len(legal) else False
            slots_out.append(info)

    # Top actions + entropy
    p_safe = np.clip(probs, 1e-12, 1.0)
    ent = float(-(probs * np.log(p_safe)).sum())
    order = np.argsort(-probs)
    top_actions = []
    for a_idx in order[:6]:
        p_val = float(probs[a_idx])
        if p_val < 0.005 and int(a_idx) != chosen:
            continue
        lbl = fight_action_label(int(a_idx)) if phase_id == 1 else screen_action_label(int(a_idx), n_slots)
        top_actions.append({"id": int(a_idx), "label": lbl, "p": r4(p_val)})

    chosen_label = fight_action_label(chosen) if phase_id == 1 else screen_action_label(chosen, n_slots)

    return {
        "step": step_idx,
        "phase": "fight" if phase_id == 1 else "screen",
        "g": general,
        "pm": pm,
        "heatmap": heatmap,
        "objects": objects_out,
        "hand": hand_out,
        "slots": slots_out,
        "set_attn": set_attn,
        "action": chosen,
        "action_label": chosen_label,
        "top_actions": top_actions,
        "legal_count": int(legal.sum()),
        "entropy": r3(ent),
        "value": r4(value),
    }


def resolve_player(target: str, device: torch.device, label: str | None = None) -> tuple[Player, dict[str, Any] | None]:
    if target in SCRIPTED_BOTS:
        return bot_player(target), None
    p, state = load_player(target, device, name=label)
    return p, state


def main() -> None:
    ap = argparse.ArgumentParser(description="Export zero-ROM battle trace + attention X-Ray JSON.")
    ap.add_argument("--ckpt", required=True, help="Seat-0 checkpoint file or run directory.")
    ap.add_argument("--opponent", default="dodger", help="Opponent: still|mover|masher|shooter|dodger or checkpoint path.")
    ap.add_argument("--out", required=True, help="Output JSON path.")
    ap.add_argument("--title", default="", help="Human-readable match title for the Web Studio.")
    ap.add_argument("--tag", default="showcase", help="Badge tag: showcase|ablation|failure-case|early-ckpt.")
    ap.add_argument("--notes", default="", help="Short commentary explaining what to watch in this match.")
    ap.add_argument("--delay", type=int, default=6, help="Seat-0 reaction delay in ticks (60 ticks = 1s).")
    ap.add_argument("--opp-delay", type=int, default=6, help="Seat-1 reaction delay when opponent is a checkpoint.")
    ap.add_argument("--level", choices=sorted(LEVELS), default="hard", help="Sampling preset (hard=greedy, normal=temp).")
    ap.add_argument("--hp", type=int, default=1000, help="Base HP for both sides.")
    ap.add_argument("--seed", type=int, default=42, help="Pool & sampling RNG seed.")
    ap.add_argument("--want", choices=["any", "win", "loss"], default="any", help="Keep first round matching outcome.")
    ap.add_argument("--max-rounds", type=int, default=12, help="Max rounds to search for requested outcome.")
    ap.add_argument("--max-frames", type=int, default=550, help="Target max frames (subsamples fight frames if exceeded).")
    ap.add_argument("--cache", default=None, help="Shared chip fingerprint cache directory.")
    ap.add_argument("--device", default="cpu", help="cpu (safe during GPU training) or cuda.")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    p0, state0 = resolve_player(args.ckpt, device)
    assert p0.model is not None and state0 is not None
    p1, state1 = resolve_player(args.opponent, device)

    cfg0 = config_from_dict(state0["config"])
    env_cfg = EnvConfig(
        games=["exe6"],
        envs=1,
        threads=1,
        builders=1,
        seed=args.seed,
        k=p0.k or cfg0.env.k,
        delay=(args.delay, max(args.delay, 30)),
        cache=args.cache,
    )
    pool = make_pool(env_cfg, fake=False, games=["exe6"], envs=1, threads=1, seed=args.seed, hp=(args.hp, args.hp))
    raw_spec = pool_spec(pool)
    spec = parse_spec(raw_spec)
    view = PoolView(pool, spec)

    pool.set_seat([0], 0, "policy")
    pool.set_delay([0], 0, args.delay)
    pool.set_k([0], 0, p0.k)

    if p1.scripted:
        pool.set_seat([0], 1, p1.bot)
        pool.set_delay([0], 1, None)
    else:
        pool.set_seat([0], 1, "policy")
        pool.set_delay([0], 1, args.opp_delay)
        pool.set_k([0], 1, p1.k)

    lvl: Level = LEVELS[args.level]
    offs = {name: field_offsets(raw_spec, name) for name in ("general", "panels", "objects", "hand", "slots")}
    fp_off = fingerprint_offsets(raw_spec)

    h0 = torch.zeros(1, p0.model.cfg.hidden, device=device)
    h1 = torch.zeros(1, p1.model.cfg.hidden, device=device) if p1.model is not None else None
    no_prev = previous_width(spec) - 1
    prev0 = torch.tensor([no_prev], dtype=torch.int64, device=device)
    prev1 = torch.tensor([no_prev], dtype=torch.int64, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    actions = np.zeros((1, 2), dtype=np.int32)
    started = 0
    best_record: dict[str, Any] | None = None
    cur_frames: list[dict[str, Any]] = []
    step_in_round = 0

    while started <= args.max_rounds:
        if view.done[0]:
            stats_list = read_round_stats(pool)
            st = stats_list[0] if stats_list else {}
            res0 = int(view.result[0])
            outcome = "win" if res0 > 0 else ("loss" if res0 < 0 else "draw")
            if started >= 1 and cur_frames:
                rec = {
                    "round_index": started,
                    "outcome": outcome,
                    "result": [int(view.result[0]), int(view.result[1])],
                    "truncated": bool(view.truncated[0]),
                    "stats": st,
                    "frames": cur_frames,
                }
                if best_record is None:
                    best_record = rec
                if args.want == "any" or outcome == args.want:
                    best_record = rec
                    break
            started += 1
            cur_frames = []
            step_in_round = 0
            h0.zero_()
            if h1 is not None:
                h1.zero_()
            prev0.fill_(no_prev)
            prev1.fill_(no_prev)

        actions.fill(0)
        ph0 = int(view.phase[0])
        ph1 = int(view.phase[1])

        if ph0 != 0:
            idx0 = torch.tensor([0], dtype=torch.int64)
            ph0_t = torch.tensor([ph0], dtype=torch.int64, device=device)
            obs0 = view.obs(idx0, device)
            out0 = forward_with_attention(p0.model, obs0, h0, prev0)
            h0 = out0["h_next"]
            lf0 = view.legal_fight[idx0].to(device)
            ls0 = view.legal_screen[idx0].to(device)
            f0_m = mask_logits(out0["fight_raw"], lf0)
            s0_m = mask_logits(out0["screen_raw"], ls0)
            act0_t, _ = select(f0_m, s0_m, ph0_t, lvl, gen)
            act0 = int(act0_t.item())
            actions[0, 0] = act0
            prev0 = previous_action(act0_t, ph0_t, spec.fight_actions)

            if started >= 1:
                active_masked = f0_m if ph0 == 1 else s0_m
                active_legal = lf0 if ph0 == 1 else ls0
                probs0 = torch.softmax(active_masked, dim=-1)[0].cpu().numpy()
                obs_x_np = {k: v[0].cpu().numpy() for k, v in obs0["x"].items()}
                obs_m_np = {k: v[0].cpu().numpy().astype(bool) for k, v in obs0["mask"].items()}
                frame = decode_frame(
                    step_idx=step_in_round,
                    phase_id=ph0,
                    obs_x=obs_x_np,
                    obs_m=obs_m_np,
                    attn_vec=out0["attn_mean"][0].cpu().numpy(),
                    ranges=out0["ranges"],
                    offs=offs,
                    fp_off=fp_off,
                    probs=probs0,
                    legal=active_legal[0].cpu().numpy().astype(bool),
                    chosen=act0,
                    value=float(out0["value"][0].item()),
                    n_slots=p0.model.n_slots,
                )
                cur_frames.append(frame)
                step_in_round += 1

        if ph1 != 0:
            idx1 = torch.tensor([1], dtype=torch.int64)
            ph1_t = torch.tensor([ph1], dtype=torch.int64, device=device)
            lf1 = view.legal_fight[idx1].to(device)
            ls1 = view.legal_screen[idx1].to(device)
            if p1.scripted:
                # Only in the env's first discarded round before set_seat activates.
                fl1 = torch.zeros(lf1.shape, device=device)
                sl1 = torch.zeros(ls1.shape, device=device)
                act1_t, _ = select(mask_logits(fl1, lf1), mask_logits(sl1, ls1), ph1_t, generator=gen)
                actions[0, 1] = int(act1_t.item())
            elif p1.model is not None and h1 is not None:
                obs1 = view.obs(idx1, device)
                f1, s1, _v1, h1 = p1.model.step(obs1, h1, prev1)
                act1_t, _ = select(mask_logits(f1, lf1), mask_logits(s1, ls1), ph1_t, lvl, gen)
                actions[0, 1] = int(act1_t.item())
                prev1 = previous_action(act1_t, ph1_t, spec.fight_actions)

        pool.step(actions)

    if best_record is None:
        raise SystemExit("Failed to capture any completed round.")

    frames = best_record["frames"]
    orig_frame_count = len(frames)
    if len(frames) > args.max_frames:
        # Preserve all screen decisions and first/last frames; evenly thin fight frames.
        stride = max(2, math.ceil(len(frames) / args.max_frames))
        frames = [
            f for i, f in enumerate(frames)
            if i == 0 or i == len(frames) - 1 or f["phase"] == "screen" or (i % stride == 0)
        ]

    # Pick representative fight + screen frames for Devpost / UI I/O inspector
    sample_fight = next((f for f in frames if f["phase"] == "fight" and len(f["objects"]) >= 2), frames[0])
    sample_screen = next((f for f in frames if f["phase"] == "screen"), None)

    n_params = sum(p.numel() for p in p0.model.parameters())
    macs_typical = int(budget_report(spec, p0.model.cfg)["typical_fight"])

    payload = {
        "schema_version": 2,
        "panel_bits": {
            "own": 1,
            "stolen": 2,
            "cracked": 4,
            "hole": 8,
            "highlight": 16,
            "own_body": 32,
            "enemy_body": 64,
            "blocker": 128,
            "own_attack": 256,
            "enemy_attack": 512,
        },
        "meta": {
            "title": args.title or f"{p0.name} vs {p1.name} (delay={args.delay})",
            "tag": args.tag,
            "notes": args.notes,
            "agent": {
                "name": p0.name,
                "update": int(state0["update"]),
                "decisions": int(state0.get("decisions", 0)),
                "k": int(p0.k or cfg0.env.k),
                "hz": round(60.0 / float(p0.k or cfg0.env.k), 1),
                "delay_ticks": args.delay,
                "delay_ms": round(args.delay * 1000.0 / 60.0, 1),
                "level": args.level,
                "params": n_params,
                "macs_typical": macs_typical,
                "model_cfg": {
                    "d": p0.model.cfg.d,
                    "layers": p0.model.cfg.layers,
                    "heads": p0.model.cfg.heads,
                    "pool_heads": p0.model.cfg.pool_heads,
                    "hidden": p0.model.cfg.hidden,
                },
            },
            "opponent": {
                "name": p1.name,
                "scripted": p1.scripted,
                "update": int(state1["update"]) if state1 else None,
                "delay_ticks": None if p1.scripted else args.opp_delay,
            },
            "hp_setting": args.hp,
            "seed": args.seed,
            "outcome": best_record["outcome"],
            "wanted": args.want,
            "round_searched": best_record["round_index"],
            "truncated": best_record["truncated"],
            "total_decisions_recorded": orig_frame_count,
            "exported_frames": len(frames),
            "round_stats": best_record["stats"],
        },
        "sample_io": {
            "fight": sample_fight,
            "screen": sample_screen,
        },
        "frames": frames,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"Exported {out_path} ({size_kb:.1f} KiB) | outcome={best_record['outcome']} "
        f"(want={args.want}, round={best_record['round_index']}) | frames={len(frames)}/{orig_frame_count}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
