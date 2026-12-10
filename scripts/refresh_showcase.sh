#!/usr/bin/env bash
# Regenerate all web/public/data/*.json showcase artifacts (including latest exe6-stage3 if available).
# Safe to run alongside active GPU training because evaluation defaults to --device cpu --threads 2.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$ROOT/web/public/data"
mkdir -p "$DATA"

BASE_CKPT="$ROOT/runs/exe6-base/checkpoints/ckpt_0002650.pt"
TEACHER_CKPT="$ROOT/runs/exe6-teacher/checkpoints/ckpt_0001100.pt"
SMOKE_CKPT="$ROOT/runs/exe6-smoke/checkpoints/ckpt_0000010.pt"

STAGE3_CKPT=""
if [ -f "$ROOT/runs/exe6-stage3/checkpoints/latest" ]; then
  latest_name="$(tr -d '[:space:]' < "$ROOT/runs/exe6-stage3/checkpoints/latest")"
  if [ -f "$ROOT/runs/exe6-stage3/checkpoints/$latest_name" ]; then
    STAGE3_CKPT="$ROOT/runs/exe6-stage3/checkpoints/$latest_name"
  fi
fi

echo "[1/4] Exporting TensorBoard curves..."
"$ROOT/scripts/ainetto.sh" metrics tb \
  --run "exe6-base=$ROOT/runs/exe6-base" \
  --run "exe6-teacher=$ROOT/runs/exe6-teacher" \
  --run "exe6-stage3=$ROOT/runs/exe6-stage3" \
  --out "$DATA/metrics_tb.json"

echo "[2/4] Exporting 6-delay stress sweep..."
SWEEP_ARGS=(
  --ckpt "Stage1-Base@2650=$BASE_CKPT"
  --ckpt "Stage2-Teacher@1100=$TEACHER_CKPT"
)
if [ -n "$STAGE3_CKPT" ]; then
  SWEEP_ARGS+=(--ckpt "Stage3-Refined=$STAGE3_CKPT")
fi
"$ROOT/scripts/ainetto.sh" metrics delay-sweep \
  "${SWEEP_ARGS[@]}" \
  --delays 2,6,12,18,24,30 \
  --bots still,mover,masher,shooter,dodger \
  --rounds 2 --hp 1000 --threads 2 --device cpu \
  --out "$DATA/delay_sweep.json"

echo "[3/4] Exporting mirrored Bradley-Terry Elo arena..."
ARENA_ARGS=(
  --ckpt "Smoke@10=$SMOKE_CKPT"
  --ckpt "Stage1-Base@2650=$BASE_CKPT"
  --ckpt "Stage2-Teacher@1100=$TEACHER_CKPT"
)
if [ -n "$STAGE3_CKPT" ]; then
  ARENA_ARGS+=(--ckpt "Stage3-Refined=$STAGE3_CKPT")
fi
"$ROOT/scripts/ainetto.sh" metrics arena \
  "${ARENA_ARGS[@]}" \
  --bots still,mover,masher,shooter,dodger \
  --delay 6 --rounds 2 --hp 1000 --threads 2 --device cpu \
  --out "$DATA/arena_eval.json"

if [ -n "$STAGE3_CKPT" ]; then
  echo "[4/4] Exporting Stage 3 spotlight trace ($STAGE3_CKPT)..."
  "$ROOT/scripts/ainetto.sh" trace \
    --ckpt "$STAGE3_CKPT" \
    --opponent shooter --delay 6 --hp 1000 --want win --max-rounds 10 --max-frames 340 \
    --title "Stage 3: Post-Fix Refined Policy vs Shooter" \
    --tag showcase \
    --notes "Stage 3 checkpoint after fixing the tired -> Beast Over custom-screen trap and scaling to 64-chunk gradient accumulation." \
    --out "$DATA/trace_stage3_shooter.json"
fi

echo "Done! Review $DATA and commit/push to auto-deploy GitHub Pages."
