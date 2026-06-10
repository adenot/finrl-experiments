#!/usr/bin/env bash
# E.33 — regret-vs-best-asset reward term on the E.17 champion recipe.
# reward = btc_log − 0.15·current_BTC_drawdown − μ·(best_logret − held_logret)
# The ONLY change vs E.17 is --regret-lambda > 0. Attacks the BTC-numéraire
# credit-assignment hole: holding BTC through a BTC rally earns ≈ 0 reward, so
# the policy gets no positive feedback for the action that defines the killer
# windows; regret makes "missed the period's winner" a direct, symmetric signal.
# Sequential train+backtest per seed, incremental writes => halt-safe.
#
# Usage: ./run_e33.sh <exp> <train_years> <regret_lambda> <seed_lo> <seed_hi>
#   e.g. ./run_e33.sh 3.33-regret01-3asset-wf     4 0.1 0 9   (2024-26 gate chain)
#        ./run_e33.sh 3.33-regret01-3asset-3yr-wf 3 0.1 0 9   (2023-26 regime chain)
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

EXP="${1:?exp name}"; TY="${2:?train-years}"; MU="${3:?regret_lambda}"; LO="${4:?seed lo}"; HI="${5:?seed hi}"
DATA="data/crypto_btc_eth_sol_processed.csv"
COMMON="--algo ppo --recurrent --discrete --lstm-hidden 16 \
  --train-years $TY --decision-freq 30 --data-path $DATA --walkforward \
  --reward-mode btc_log_dd --dd-penalty-lambda 0.15 --regret-lambda $MU --exp $EXP"

echo "=== E.33  exp=$EXP  train_years=$TY  regret_lambda=$MU  seeds=$LO..$HI  $(date -u +%FT%TZ) ==="
for SEED in $(seq "$LO" "$HI"); do
  echo "--- seed $SEED train  $(date -u +%T) ---"
  python -m finrl_x.train $COMMON --total-timesteps 15000 --seed "$SEED" >/dev/null 2>&1
  echo "--- seed $SEED backtest $(date -u +%T) ---"
  python -m finrl_x.backtest --algo ppo --recurrent --discrete \
    --train-years "$TY" --decision-freq 30 --data-path "$DATA" --walkforward \
    --exp "$EXP" --seed "$SEED" 2>&1 | grep -E "BTC stack|BTC MaxDD|walk-forward" || true
done
echo "=== done $EXP  $(date -u +%FT%TZ) ==="
