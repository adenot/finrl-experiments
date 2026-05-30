#!/usr/bin/env bash
# E.30 — in-env fractional position sizing. E.17 champion recipe (RecurrentPPO h=16,
# monthly, btc_log_dd lambda=0.15, 3-asset) EXCEPT the action space: continuous
# softmax weights over {BTC,ETH,SOL,cash} (NO --discrete) instead of all-in one-hot.
# This is the real test of the fractional sizing the user authorized: the policy can
# hold e.g. 60% BTC / 40% cash and scale exposure to conviction, rather than being
# forced all-in. EVAL.2's post-hoc vol-targeting proxy was null, but it could only
# rescale the aggregate BTC-eq return; here the policy sees per-asset state and sizes
# directly. Judged on the honest crowd vote (--continuous: ensemble averages weight
# vectors) with the EVAL noise band, on the 3yr/2023-26 regime chain (ref 0.857).
# NOTE: E.23 ran continuous on a 5-asset universe (XRP/DOGE noise); this is the
# clean 3-asset continuous run that was never done.
#
# Usage: ./run_e30.sh <exp> <train_years> <seed_lo> <seed_hi>
#   e.g. ./run_e30.sh 3.30-cont-3asset-3yr-wf 3 0 9   (2023-26 chain)
#        ./run_e30.sh 3.30-cont-3asset-wf     4 0 9   (2024-26 chain)
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

EXP="${1:?exp name}"; TY="${2:?train-years}"; LO="${3:?seed lo}"; HI="${4:?seed hi}"
DATA="data/crypto_btc_eth_sol_processed.csv"
# continuous = NO --discrete; keep RecurrentPPO h=16 + btc_log_dd 0.15 (one variable
# vs E.17: action space discrete one-hot -> continuous simplex weights).
COMMON="--algo ppo --recurrent --lstm-hidden 16 \
  --train-years $TY --decision-freq 30 --data-path $DATA --walkforward \
  --reward-mode btc_log_dd --dd-penalty-lambda 0.15 --exp $EXP"

echo "=== E.30 continuous  exp=$EXP  train_years=$TY  seeds=$LO..$HI  $(date -u +%FT%TZ) ==="
for SEED in $(seq "$LO" "$HI"); do
  echo "--- seed $SEED train  $(date -u +%T) ---"
  python -m finrl_x.train $COMMON --total-timesteps 15000 --seed "$SEED" >/dev/null 2>&1
  echo "--- seed $SEED backtest $(date -u +%T) ---"
  python -m finrl_x.backtest --algo ppo --recurrent \
    --train-years "$TY" --decision-freq 30 --data-path "$DATA" --walkforward \
    --exp "$EXP" --seed "$SEED" 2>&1 | grep -E "BTC stack|BTC MaxDD|walk-forward" || true
done
echo "=== done $EXP  $(date -u +%FT%TZ) ==="
echo "Evaluate: python -m select_ensemble_oos --exp $EXP --continuous --seed-pool $LO-$HI --top-k $((HI-LO+1)) --recurrent --data-path $DATA --decision-freq 30 --train-years $TY"
