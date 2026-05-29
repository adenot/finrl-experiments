#!/usr/bin/env bash
# E.25 — macro-feature run. E.17 champion recipe (WITH cash, Discrete(4),
# RecurrentPPO h=16, monthly, btc_log_dd lambda=0.15) on the macro-augmented
# dataset. One clean variable vs E.17: +3 cross-market macro features.
# Trains then backtests each seed sequentially (memory-safe on 2-vCPU/1.8GB),
# incremental writes => halt-safe. Resume after a halt by raising <lo>.
#
# Usage: ./run_e25.sh <exp> <train_years> <seed_lo> <seed_hi>
#   e.g. ./run_e25.sh 3.25-macro-3asset-wf 4 0 9       (2024-26 chain)
#        ./run_e25.sh 3.25-macro-3asset-3yr-wf 3 0 9   (2023-26 chain)
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

EXP="${1:?exp name}"; TY="${2:?train-years}"; LO="${3:?seed lo}"; HI="${4:?seed hi}"
DATA="data/crypto_btc_eth_sol_macro_processed.csv"
COMMON="--algo ppo --recurrent --discrete --lstm-hidden 16 \
  --train-years $TY --decision-freq 30 --data-path $DATA --walkforward \
  --reward-mode btc_log_dd --dd-penalty-lambda 0.15 --exp $EXP"

echo "=== E.25  exp=$EXP  train_years=$TY  seeds=$LO..$HI  $(date -u +%FT%TZ) ==="
for SEED in $(seq "$LO" "$HI"); do
  echo "--- seed $SEED train  $(date -u +%T) ---"
  python -m finrl_x.train $COMMON --total-timesteps 15000 --seed "$SEED" >/dev/null 2>&1
  echo "--- seed $SEED backtest $(date -u +%T) ---"
  python -m finrl_x.backtest --algo ppo --recurrent --discrete \
    --train-years "$TY" --decision-freq 30 --data-path "$DATA" --walkforward \
    --exp "$EXP" --seed "$SEED" 2>&1 | grep -E "BTC stack|BTC MaxDD|walk-forward" || true
done
echo "=== done $EXP  $(date -u +%FT%TZ) ==="
