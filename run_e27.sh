#!/usr/bin/env bash
# E.27 — expanding-window training. E.26 recipe (base 12-feat CSV, WITH cash,
# RecurrentPPO h=16, Discrete(4), monthly, btc_log_dd lambda=0.15, ent_coef=0.01)
# + --expanding: each fold trains on ALL history from the first date, not a fixed
# --train-years window. Same test schedule as the fixed run => directly comparable
# to E.26 (3yr/2023-26 crowd 0.751). The ONLY change vs E.26 is the training window.
# Sequential train+backtest per seed, incremental writes => halt-safe.
#
# Usage: ./run_e27.sh <exp> <train_years_anchor> <seed_lo> <seed_hi>
#   e.g. ./run_e27.sh 3.27-expand-3asset-3yr-wf 3 0 9   (2023-26 test schedule)
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

EXP="${1:?exp name}"; TY="${2:?train-years anchor}"; LO="${3:?seed lo}"; HI="${4:?seed hi}"
DATA="data/crypto_btc_eth_sol_processed.csv"
COMMON="--algo ppo --recurrent --discrete --lstm-hidden 16 \
  --train-years $TY --decision-freq 30 --data-path $DATA --walkforward --expanding \
  --reward-mode btc_log_dd --dd-penalty-lambda 0.15 --ent-coef 0.01 --exp $EXP"

echo "=== E.27  exp=$EXP  anchor=${TY}yr  EXPANDING  seeds=$LO..$HI  $(date -u +%FT%TZ) ==="
for SEED in $(seq "$LO" "$HI"); do
  echo "--- seed $SEED train  $(date -u +%T) ---"
  python -m finrl_x.train $COMMON --total-timesteps 15000 --seed "$SEED" >/dev/null 2>&1
  echo "--- seed $SEED backtest $(date -u +%T) ---"
  python -m finrl_x.backtest --algo ppo --recurrent --discrete \
    --train-years "$TY" --decision-freq 30 --data-path "$DATA" --walkforward --expanding \
    --exp "$EXP" --seed "$SEED" 2>&1 | grep -E "BTC stack|BTC MaxDD|walk-forward" || true
done
echo "=== done $EXP  $(date -u +%FT%TZ) ==="
