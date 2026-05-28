#!/usr/bin/env bash
# E.24c — drop-cash Discrete(N) RL run.
# Trains then backtests each seed sequentially (memory-safe on the 2-vCPU/1.8GB
# box) writing models + results.json incrementally, so a halt mid-run leaves
# every completed seed usable. Re-running skips nothing (SB3 retrains) — to
# resume after a halt, narrow SEED_LO/SEED_HI to the seeds not yet done.
#
# Usage: ./run_e24c.sh <exp> <train_years> <seed_lo> <seed_hi>
#   e.g. ./run_e24c.sh 3.24c-nocash-3asset-wf 4 0 19   (2024-26 chain)
#        ./run_e24c.sh 3.24c-nocash-3asset-3yr-wf 3 0 19 (2023-26 chain)
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

EXP="${1:?exp name}"; TY="${2:?train-years}"; LO="${3:?seed lo}"; HI="${4:?seed hi}"
DATA="data/crypto_btc_eth_sol_processed.csv"
COMMON="--algo ppo --recurrent --discrete --no-cash --lstm-hidden 16 \
  --train-years $TY --decision-freq 30 --data-path $DATA --walkforward \
  --reward-mode btc_log_dd --dd-penalty-lambda 0.15 --exp $EXP"

echo "=== E.24c  exp=$EXP  train_years=$TY  seeds=$LO..$HI  $(date -u +%FT%TZ) ==="
for SEED in $(seq "$LO" "$HI"); do
  echo "--- seed $SEED train  $(date -u +%T) ---"
  python -m finrl_x.train $COMMON --total-timesteps 15000 --seed "$SEED" >/dev/null 2>&1
  echo "--- seed $SEED backtest $(date -u +%T) ---"
  python -m finrl_x.backtest --algo ppo --recurrent --discrete --no-cash \
    --train-years "$TY" --decision-freq 30 --data-path "$DATA" --walkforward \
    --exp "$EXP" --seed "$SEED" 2>&1 | grep -E "BTC stack|BTC MaxDD|walk-forward" || true
done
echo "=== done $EXP  $(date -u +%FT%TZ) ==="
