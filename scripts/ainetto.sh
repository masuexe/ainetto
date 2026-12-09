#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAITO_DIR="${SAITO_DIR:-$(cd "$ROOT/../saito" && pwd)}"
TRAIN_DIR="$SAITO_DIR/training"
CACHE_DIR="${AINETTO_CACHE:-$ROOT/cache}"
RUNS_DIR="${AINETTO_RUNS:-$ROOT/runs}"
WEIGHTS_DIR="${AINETTO_WEIGHTS:-$ROOT/weights}"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

mkdir -p "$CACHE_DIR" "$RUNS_DIR" "$WEIGHTS_DIR"

usage() {
  cat <<'EOF'
Usage: scripts/ainetto.sh <command> [args...]

Commands:
  check                         Verify CUDA GPU, PyTorch, saito_gym, and EXE6 pool.
  build-bridge                  Build the saito_gym Rust-Python extension in release mode.
  bench [extra bench args...]   Benchmark EXE6 simulation, GPU update, and overlapped loop.
  train <name> [config] [...]   Run EXE6 training into runs/<name> with shared chip cache.
  eval <run_dir> [...]          Evaluate a checkpoint/run against EXE6 bots and report Elo.
  export <run_dir> [out_file]   Export safetensors weights + parity fixture for saito.
  play <weights_file>           Launch saito with --features ai and SAITO_AI_WEIGHTS set.
  trace [args...]               Export zero-ROM battle trace + attention X-Ray JSON.
  metrics [tb|delay-sweep|arena ...]  Export TB curves, delay sweep, or Elo arena JSON.
  preview [port]                Serve the zero-ROM Web Attention X-Ray Studio locally.
EOF
}

cmd="${1:-}"
shift || true

case "$cmd" in
  check)
    cd "$TRAIN_DIR"
    uv run --no-sync python - <<'PY'
import torch
import saito_gym

cuda = torch.cuda.is_available()
dev = torch.cuda.get_device_name(0) if cuda else "cpu"
print(f"torch {torch.__version__} | cuda={cuda} | device={dev}")
if cuda:
    props = torch.cuda.get_device_properties(0)
    print(f"vram {props.total_memory / 2**20:.0f} MiB")
pool = saito_gym.Pool(games=["exe6"], envs=2, threads=1, seed=1)
spec = pool.spec()
print(f"saito_gym exe6 ok | spec={spec['hash'][:12]} | sets={','.join(spec['sets'])}")
PY
    ;;

  build-bridge)
    cd "$TRAIN_DIR"
    uv run --no-sync maturin develop --release --uv --manifest-path bridge/Cargo.toml
    ;;

  bench)
    cd "$TRAIN_DIR"
    uv run --no-sync python -m saito_ai.bench \
      --games exe6 \
      --envs 256 \
      --threads 16 \
      --torch-threads 2 \
      --update-threads 2 \
      --steps 128 \
      --device auto \
      --variants base \
      --loop 6 \
      --set ppo.minibatch_chunks=16 \
      --set "env.cache=\"$CACHE_DIR\"" \
      "$@"
    ;;

  train)
    name="${1:-}"
    if [ -z "$name" ]; then
      echo "error: train requires <name>" >&2
      usage
      exit 2
    fi
    shift
    cfg="${1:-$ROOT/configs/exe6_rtx4060_baseline.toml}"
    if [ -f "$cfg" ]; then
      shift || true
    elif [ -f "$ROOT/$cfg" ]; then
      cfg="$ROOT/$cfg"
      shift || true
    else
      cfg="$ROOT/configs/exe6_rtx4060_baseline.toml"
    fi
    cfg="$(realpath "$cfg")"
    run_dir="$RUNS_DIR/$name"
    extra=()
    while [ "$#" -gt 0 ]; do
      if [ "$1" = "--init-from" ] && [ "$#" -ge 2 ]; then
        extra+=("--init-from" "$(realpath "$2")")
        shift 2
      else
        extra+=("$1")
        shift
      fi
    done
    cd "$TRAIN_DIR"
    exec uv run --no-sync python -m saito_ai.train \
      --run-dir "$run_dir" \
      --config "$cfg" \
      --set "env.cache=\"$CACHE_DIR\"" \
      "${extra[@]}"
    ;;

  eval)
    target="${1:-}"
    if [ -z "$target" ]; then
      echo "error: eval requires <run_dir or checkpoint>" >&2
      usage
      exit 2
    fi
    shift
    target="$(realpath "$target")"
    extra=()
    while [ "$#" -gt 0 ]; do
      if [ "$1" = "--vs" ] && [ "$#" -ge 2 ]; then
        extra+=("--vs" "$(realpath "$2")")
        shift 2
      else
        extra+=("$1")
        shift
      fi
    done
    cd "$TRAIN_DIR"
    dev="$(uv run --no-sync python -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')"
    exec uv run --no-sync python -m saito_ai.evaluate "$target" --games exe6 --device "$dev" "${extra[@]}"
    ;;

  export)
    target="${1:-}"
    if [ -z "$target" ]; then
      echo "error: export requires <run_dir or checkpoint>" >&2
      usage
      exit 2
    fi
    shift
    target="$(realpath "$target")"
    out="${1:-$WEIGHTS_DIR/$(basename "$target").safetensors}"
    out="$(realpath -m "$out")"
    cd "$TRAIN_DIR"
    exec uv run --no-sync python -m saito_ai.export "$target" --out "$out"
    ;;

  play)
    weights="${1:-}"
    if [ -z "$weights" ]; then
      echo "error: play requires <weights_file>" >&2
      usage
      exit 2
    fi
    weights="$(realpath "$weights")"
    cd "$SAITO_DIR"
    exec env SAITO_AI_WEIGHTS="$weights" cargo run --release -p saito --features ai --bin saito
    ;;

  trace)
    cd "$TRAIN_DIR"
    exec uv run --no-sync python "$ROOT/scripts/export_trace.py" --cache "$CACHE_DIR" "$@"
    ;;

  metrics)
    sub="${1:-}"
    if [ -z "$sub" ]; then
      echo "error: metrics requires <tb|delay-sweep>" >&2
      usage
      exit 2
    fi
    shift
    cd "$TRAIN_DIR"
    if [ "$sub" = "delay-sweep" ] || [ "$sub" = "arena" ]; then
      exec uv run --no-sync python "$ROOT/scripts/export_metrics.py" "$sub" --cache "$CACHE_DIR" "$@"
    else
      exec uv run --no-sync python "$ROOT/scripts/export_metrics.py" "$sub" "$@"
    fi
    ;;

  preview)
    port="${1:-4173}"
    echo "Serving AINetto Attention X-Ray Studio at http://127.0.0.1:${port}/"
    exec python3 -m http.server "$port" --bind 127.0.0.1 --directory "$ROOT/web"
    ;;

  *)
    usage
    exit 2
    ;;
esac
