#!/usr/bin/env bash
# E.26 — attack overfitting via entropy regularization. E.17 champion recipe on the
# BASE 12-feature 3-asset CSV (no macro), WITH cash, Discrete(4), RecurrentPPO h=16,
# monthly, btc_log_dd lambda=0.15 — the ONLY change vs E.17 is --ent-coef > 0.
# Judged primarily on the 3yr/2023-26 regime-robustness chain (E.17 ref 0.857).
# Sequential train+backtest per seed, incremental writes => halt-safe.
#
# Usage: ./run_e26.sh <exp> <train_years> <ent_coef> <seed_lo> <seed_hi>
#   e.g. ./run_e26.sh 3.26-ent01-3asset-3yr-wf 3 0.01 0 9   (2023-26 chain)
#        ./run_e26.sh 3.26-ent01-3asset-wf     4 0.01 0 9   (2024-26 chain)
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

EXP="${1:?exp name}"; TY="${2:?train-years}"; EC="${3:?ent_coef}"; LO="${4:?seed lo}"; HI="${5:?seed hi}"
DATA="data/crypto_btc_eth_sol_processed.csv"
COMMON="--algo ppo --recurrent --discrete --lstm-hidden 16 \
  --train-years $TY --decision-freq 30 --data-path $DATA --walkforward \
  --reward-mode btc_log_dd --dd-penalty-lambda 0.15 --ent-coef $EC --exp $EXP"

echo "=== E.26  exp=$EXP  train_years=$TY  ent_coef=$EC  seeds=$LO..$HI  $(date -u +%FT%TZ) ==="
for SEED in $(seq "$LO" "$HI"); do
  echo "--- seed $SEED train  $(date -u +%T) ---"
  python -m finrl_x.train $COMMON --total-timesteps 15000 --seed "$SEED" >/dev/null 2>&1
  echo "--- seed $SEED backtest $(date -u +%T) ---"
  python -m finrl_x.backtest --algo ppo --recurrent --discrete \
    --train-years "$TY" --decision-freq 30 --data-path "$DATA" --walkforward \
    --exp "$EXP" --seed "$SEED" 2>&1 | grep -E "BTC stack|BTC MaxDD|walk-forward" || true
done
echo "=== done $EXP  $(date -u +%FT%TZ) ==="
