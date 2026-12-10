#!/usr/bin/env python3
"""Export training curves, reaction-delay stress tests, and arena Elo matrices as web-ready JSON."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

from saito_ai.config import LEVELS, EnvConfig, Level, config_from_dict
from saito_ai.envs import make_pool, pool_spec
from saito_ai.evaluate import (
    TICKS_PER_MINUTE,
    bot_player,
    elo,
    elo_results,
    load_player,
    round_robin_pairs,
    run_matches,
)
from saito_ai.spec import parse_spec

TB_TAGS = [
    "elo/learner",
    "decisions",
    "sps_decisions",
    "hp_level",
    "judged",
    "ppo/explained_variance",
    "ppo/entropy",
    "ppo/approx_kl",
    "league/winrate_still",
    "league/winrate_mover",
    "league/winrate_masher",
    "league/winrate_shooter",
    "league/winrate_dodger",
    "behavior/bot/attacks_landed",
    "behavior/bot/chips_used",
    "behavior/bot/hp_gain",
    "behavior/bot/hits_taken",
    "behavior/bot/ticks",
    "model/macs_measured_fight",
]


def downsample(points: list[tuple[int, float]], max_points: int) -> list[list[float]]:
    if len(points) <= max_points:
        return [[int(s), round(float(v), 5)] for s, v in points]
    stride = (len(points) - 1) / float(max_points - 1)
    idxs = sorted({min(len(points) - 1, int(round(i * stride))) for i in range(max_points)} | {0, len(points) - 1})
    return [[int(points[i][0]), round(float(points[i][1]), 5)] for i in idxs]


def cmd_tb(args: argparse.Namespace) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    runs_out: dict[str, Any] = {}
    for spec_str in args.run:
        if "=" in spec_str:
            name, path_str = spec_str.split("=", 1)
        else:
            path_str = spec_str
            name = Path(path_str).name
        run_dir = Path(path_str)
        tb_dir = run_dir / "tb" if (run_dir / "tb").is_dir() else run_dir
        ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
        ea.Reload()
        avail = set(ea.Tags().get("scalars", []))
        series: dict[str, list[list[float]]] = {}
        latest: dict[str, float] = {}
        for tag in TB_TAGS:
            if tag not in avail:
                continue
            pts = [(int(e.step), float(e.value)) for e in ea.Scalars(tag)]
            if not pts:
                continue
            series[tag] = downsample(pts, args.max_points)
            latest[tag] = round(pts[-1][1], 5)

        cfg_path = run_dir / "config.json"
        cfg_summary: dict[str, Any] = {}
        if cfg_path.is_file():
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_summary = {
                "k": raw.get("env", {}).get("k"),
                "delay": raw.get("env", {}).get("delay"),
                "landed_bonus": raw.get("env", {}).get("landed_bonus"),
                "judged_cost": raw.get("reward", {}).get("judged_cost"),
                "envs": raw.get("env", {}).get("envs"),
            }

        max_step = max((pts[-1][0] for pts in series.values() if pts), default=0)
        runs_out[name] = {
            "name": name,
            "max_update": max_step,
            "config": cfg_summary,
            "latest": latest,
            "series": series,
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"schema_version": 1, "runs": runs_out}, indent=2), encoding="utf-8")
    print(f"Exported TensorBoard metrics -> {out_path} ({len(runs_out)} run(s))", file=sys.stderr)


def summarize_records(records: list[dict[str, Any]], agent_name: str) -> dict[str, Any]:
    wins = losses = draws = trunc = judged = 0
    hp_gains: list[float] = []
    atk_per_min: list[float] = []
    hits_per_min: list[float] = []
    chips_per_min: list[float] = []
    by_opp: dict[str, dict[str, float]] = {}

    for rec in records:
        if rec["truncated"]:
            trunc += 1
            continue
        p0, p1 = rec["players"]
        seat = 0 if p0 == agent_name else 1
        opp = p1 if seat == 0 else p0
        res = rec["result"][seat]
        st = rec["stats"]
        s_seat = st["seats"][seat]
        ticks = max(1, int(st.get("ticks", 1)))
        mins = ticks / float(TICKS_PER_MINUTE)

        b = by_opp.setdefault(opp, {"w": 0, "l": 0, "d": 0, "n": 0, "hp_gain": 0.0})
        b["n"] += 1
        if res > 0:
            wins += 1
            b["w"] += 1
        elif res < 0:
            losses += 1
            b["l"] += 1
        else:
            draws += 1
            b["d"] += 1

        if st.get("ending") == "judged":
            judged += 1
        hg = float(s_seat.get("hp_gain", 0.0))
        hp_gains.append(hg)
        b["hp_gain"] += hg
        atk_per_min.append(float(s_seat.get("attacks_landed", 0.0)) / mins)
        hits_per_min.append(float(s_seat.get("hits_taken", 0.0)) / mins)
        chips_per_min.append(float(s_seat.get("chips_used", 0.0)) / mins)

    total = max(1, wins + losses + draws)
    per_opp = {
        opp: {
            "rounds": int(v["n"]),
            "winrate": round((v["w"] + 0.5 * v["d"]) / max(1, v["n"]), 4),
            "wins": int(v["w"]),
            "losses": int(v["l"]),
            "draws": int(v["d"]),
            "avg_hp_gain": round(v["hp_gain"] / max(1, v["n"]), 4),
        }
        for opp, v in sorted(by_opp.items())
    }
    return {
        "rounds": wins + losses + draws,
        "truncated": trunc,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "winrate": round((wins + 0.5 * draws) / total, 4),
        "judged_rate": round(judged / total, 4),
        "avg_hp_gain": round(sum(hp_gains) / max(1, len(hp_gains)), 4),
        "attacks_landed_per_min": round(sum(atk_per_min) / max(1, len(atk_per_min)), 2),
        "hits_taken_per_min": round(sum(hits_per_min) / max(1, len(hits_per_min)), 2),
        "chips_used_per_min": round(sum(chips_per_min) / max(1, len(chips_per_min)), 2),
        "by_opponent": per_opp,
    }


def cmd_delay_sweep(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    delays = [int(x.strip()) for x in args.delays.split(",") if x.strip()]
    bots = [x.strip() for x in args.bots.split(",") if x.strip()]
    bot_objs = [bot_player(b) for b in bots]

    models_out: list[dict[str, Any]] = []
    for ckpt_spec in args.ckpt:
        if "=" in ckpt_spec:
            label, path_str = ckpt_spec.split("=", 1)
        else:
            path_str = ckpt_spec
            label = None
        player, state = load_player(path_str, device, name=label)
        cfg = config_from_dict(state["config"])
        pairs = []
        for b in bot_objs:
            pairs.append((player, b))
            pairs.append((b, player))

        env_cfg = EnvConfig(
            games=["exe6"],
            envs=len(pairs),
            threads=args.threads,
            builders=1,
            seed=args.seed,
            k=player.k or cfg.env.k,
            delay=(min(delays), max(delays)),
            cache=args.cache,
        )
        pool = make_pool(
            env_cfg,
            fake=False,
            games=["exe6"],
            envs=len(pairs),
            threads=args.threads,
            seed=args.seed,
            hp=(args.hp, args.hp),
        )
        spec = parse_spec(pool_spec(pool))

        sweep_rows = []
        base_lvl = LEVELS[args.level]
        for d in delays:
            lvl = dataclasses.replace(base_lvl, delay=d)
            recs = run_matches(pool, spec, pairs, rounds=args.rounds, level=lvl, device=device, seed=args.seed + d, duplicate=True)
            summary = summarize_records(recs, player.name)
            row = {
                "delay_ticks": d,
                "delay_ms": round(d * 1000.0 / 60.0, 1),
                **summary,
            }
            sweep_rows.append(row)
            print(
                f"[{player.name}] delay={d:2d} ({row['delay_ms']:5.1f}ms) | "
                f"winrate={row['winrate']*100:5.1f}% | hp_gain={row['avg_hp_gain']:+.3f} | "
                f"atk/m={row['attacks_landed_per_min']:.1f}",
                file=sys.stderr,
            )

        models_out.append(
            {
                "name": player.name,
                "update": int(state["update"]),
                "k": int(player.k or cfg.env.k),
                "hp": args.hp,
                "level": args.level,
                "bots": bots,
                "rounds_per_pair": args.rounds,
                "sweep": sweep_rows,
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"schema_version": 1, "models": models_out}, indent=2), encoding="utf-8")
    print(f"Exported delay sweep -> {out_path}", file=sys.stderr)


def cmd_arena(args: argparse.Namespace) -> None:
    """Run mirrored duplicate round-robin across checkpoints + bots and export Bradley-Terry Elo & matrix."""
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    players = []
    ckpt_meta: dict[str, dict[str, Any]] = {}
    first_k = 4
    for ckpt_spec in args.ckpt:
        if "=" in ckpt_spec:
            label, path_str = ckpt_spec.split("=", 1)
        else:
            path_str = ckpt_spec
            label = None
        p, st = load_player(path_str, device, name=label)
        cfg = config_from_dict(st["config"])
        first_k = p.k or cfg.env.k
        players.append(p)
        ckpt_meta[p.name] = {"update": int(st["update"]), "k": int(p.k or cfg.env.k), "scripted": False}

    bots = [x.strip() for x in args.bots.split(",") if x.strip()]
    anchors = []
    for b in bots:
        bp = bot_player(b)
        players.append(bp)
        anchors.append(bp.name)
        ckpt_meta[bp.name] = {"update": None, "k": None, "scripted": True}

    n_matchups = len(players) * (len(players) - 1) // 2
    pairs = round_robin_pairs(players, envs=2 * n_matchups)
    env_cfg = EnvConfig(
        games=["exe6"],
        envs=len(pairs),
        threads=args.threads,
        builders=1,
        seed=args.seed,
        k=first_k,
        delay=(args.delay, max(args.delay, 30)),
        cache=args.cache,
    )
    pool = make_pool(
        env_cfg,
        fake=False,
        games=["exe6"],
        envs=len(pairs),
        threads=args.threads,
        seed=args.seed,
        hp=(args.hp, args.hp),
    )
    spec = parse_spec(pool_spec(pool))
    base_lvl = LEVELS[args.level]
    lvl = dataclasses.replace(base_lvl, delay=args.delay)
    recs = run_matches(pool, spec, pairs, rounds=args.rounds, level=lvl, device=device, seed=args.seed, duplicate=True)

    ratings = elo(elo_results(recs), anchors=anchors)
    matrix: dict[str, dict[str, dict[str, Any]]] = {}
    for rec in recs:
        if rec["truncated"]:
            continue
        for seat in (0, 1):
            me, opp = rec["players"][seat], rec["players"][1 - seat]
            cell = matrix.setdefault(me, {}).setdefault(opp, {"w": 0, "l": 0, "d": 0, "n": 0, "hp_gain": 0.0})
            res = rec["result"][seat]
            cell["n"] += 1
            if res > 0:
                cell["w"] += 1
            elif res < 0:
                cell["l"] += 1
            else:
                cell["d"] += 1
            cell["hp_gain"] += float(rec["stats"]["seats"][seat].get("hp_gain", 0.0))

    matrix_out: dict[str, dict[str, dict[str, Any]]] = {}
    for me, opps in matrix.items():
        matrix_out[me] = {}
        for opp, c in opps.items():
            n = max(1, c["n"])
            matrix_out[me][opp] = {
                "rounds": c["n"],
                "winrate": round((c["w"] + 0.5 * c["d"]) / n, 4),
                "wins": c["w"],
                "losses": c["l"],
                "draws": c["d"],
                "avg_hp_gain": round(c["hp_gain"] / n, 4),
            }

    leaderboard = [
        {"name": name, "elo": round(float(score), 1), **ckpt_meta.get(name, {})}
        for name, score in sorted(ratings.items(), key=lambda kv: -kv[1])
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "config": {"delay_ticks": args.delay, "hp": args.hp, "level": args.level, "rounds_per_pair": args.rounds},
        "leaderboard": leaderboard,
        "matrix": matrix_out,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for row in leaderboard:
        print(f"  {row['name']:<20} Elo {row['elo']:6.1f}", file=sys.stderr)
    print(f"Exported arena Elo -> {out_path}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export TensorBoard metrics and reaction-delay stress tests.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tb = sub.add_parser("tb", help="Extract TensorBoard scalar curves to JSON.")
    p_tb.add_argument("--run", action="append", required=True, help="Run spec: name=path or path.")
    p_tb.add_argument("--out", required=True, help="Output JSON path.")
    p_tb.add_argument("--max-points", type=int, default=180, help="Max points per scalar series.")
    p_tb.set_defaults(func=cmd_tb)

    p_ds = sub.add_parser("delay-sweep", help="Evaluate checkpoint(s) across reaction delays.")
    p_ds.add_argument("--ckpt", action="append", required=True, help="Checkpoint spec: label=path or path.")
    p_ds.add_argument("--out", required=True, help="Output JSON path.")
    p_ds.add_argument("--delays", default="2,6,12,18,24,30", help="Comma-separated delay ticks.")
    p_ds.add_argument("--bots", default="still,mover,masher,shooter,dodger", help="Comma-separated scripted bots.")
    p_ds.add_argument("--rounds", type=int, default=2, help="Rounds per mirrored pair (x2 total per bot).")
    p_ds.add_argument("--hp", type=int, default=1000, help="Base HP for evaluation.")
    p_ds.add_argument("--level", choices=sorted(LEVELS), default="hard", help="Sampling preset.")
    p_ds.add_argument("--threads", type=int, default=2, help="Worker threads (keep low during active training).")
    p_ds.add_argument("--seed", type=int, default=101, help="Evaluation seed.")
    p_ds.add_argument("--cache", default=None, help="Shared chip fingerprint cache directory.")
    p_ds.add_argument("--device", default="cpu", help="cpu (safe during GPU training) or cuda.")
    p_ds.set_defaults(func=cmd_delay_sweep)

    p_ar = sub.add_parser("arena", help="Run duplicate round-robin across checkpoints and bots for Elo & matrix.")
    p_ar.add_argument("--ckpt", action="append", required=True, help="Checkpoint spec: label=path or path.")
    p_ar.add_argument("--out", required=True, help="Output JSON path.")
    p_ar.add_argument("--bots", default="still,mover,masher,shooter,dodger", help="Comma-separated scripted bots.")
    p_ar.add_argument("--delay", type=int, default=6, help="Evaluation reaction delay ticks.")
    p_ar.add_argument("--rounds", type=int, default=2, help="Rounds per mirrored pair.")
    p_ar.add_argument("--hp", type=int, default=1000, help="Base HP for evaluation.")
    p_ar.add_argument("--level", choices=sorted(LEVELS), default="hard", help="Sampling preset.")
    p_ar.add_argument("--threads", type=int, default=2, help="Worker threads.")
    p_ar.add_argument("--seed", type=int, default=202, help="Evaluation seed.")
    p_ar.add_argument("--cache", default=None, help="Shared chip fingerprint cache directory.")
    p_ar.add_argument("--device", default="cpu", help="cpu (safe during GPU training) or cuda.")
    p_ar.set_defaults(func=cmd_arena)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
