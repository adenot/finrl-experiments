#!/usr/bin/env bash
# E.28 — stationary block-bootstrap regime augmentation. E.17 champion recipe on
# the BASE 12-feature 3-asset CSV (no macro), WITH cash, Discrete(4), RecurrentPPO
# h=16, monthly, btc_log_dd lambda=0.15 — the ONLY change vs E.17 is that each
# training episode trains on one of K stationary-block-bootstrap REORDERINGS of the
# real train window (--augment-bootstrap K). Eval/backtest stay on real OOS data.
# Judged primarily on the 3yr/2023-26 regime-robustness chain (E.17 ref 0.857).
# Sequential train+backtest per seed, incremental writes => halt-safe.
#
# Usage: ./run_e28.sh <exp> <train_years> <K> <block_mean> <seed_lo> <seed_hi>
#   e.g. ./run_e28.sh 3.28-boot128-3asset-3yr-wf 3 128 40 0 9   (2023-26 chain)
#        ./run_e28.sh 3.28-boot128-3asset-wf     4 128 40 0 9   (2024-26 chain)
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

EXP="${1:?exp name}"; TY="${2:?train-years}"; K="${3:?K paths}"; BM="${4:?block mean}"
LO="${5:?seed lo}"; HI="${6:?seed hi}"
DATA="data/crypto_btc_eth_sol_processed.csv"
COMMON="--algo ppo --recurrent --discrete --lstm-hidden 16 \
  --train-years $TY --decision-freq 30 --data-path $DATA --walkforward \
  --reward-mode btc_log_dd --dd-penalty-lambda 0.15 \
  --augment-bootstrap $K --bootstrap-block-mean $BM --exp $EXP"

echo "=== E.28  exp=$EXP  train_years=$TY  K=$K  block=$BM  seeds=$LO..$HI  $(date -u +%FT%TZ) ==="
for SEED in $(seq "$LO" "$HI"); do
  echo "--- seed $SEED train  $(date -u +%T) ---"
  python -m finrl_x.train $COMMON --total-timesteps 15000 --seed "$SEED" >/dev/null 2>&1
  echo "--- seed $SEED backtest $(date -u +%T) ---"
  python -m finrl_x.backtest --algo ppo --recurrent --discrete \
    --train-years "$TY" --decision-freq 30 --data-path "$DATA" --walkforward \
    --exp "$EXP" --seed "$SEED" 2>&1 | grep -E "BTC stack|BTC MaxDD|walk-forward" || true
done
echo "=== done $EXP  $(date -u +%FT%TZ) ==="
