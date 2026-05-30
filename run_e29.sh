#!/usr/bin/env bash
# E.29 — distributional RL (QR-DQN). E.17 champion setup EXCEPT the learner: a
# feedforward QR-DQN distributional critic (n_quantiles=25, net=[16]) replaces the
# RecurrentPPO scalar-value LSTM. Discrete(4){BTC,ETH,SOL,cash}, monthly, reward
# btc_log_dd lambda=0.15 held identical to E.17 so the ONLY change is the learner
# (alpha=1.0 = plain QR-DQN, no CVaR distortion yet — that is the E.29b follow-up).
# First question: does a distributional critic even match the LSTM champion?
# Judged on the honest crowd vote with the EVAL bootstrap noise band, on the
# 3yr/2023-26 regime chain (E.17 ref 0.857) and 4yr/2024-26 (E.17 ref 1.545).
# CONFOUND to remember: this drops the LSTM, so a loss may be the missing memory,
# not the distributional idea.
#
# Usage: ./run_e29.sh <exp> <train_years> <seed_lo> <seed_hi>
#   e.g. ./run_e29.sh 3.29-qrdqn-3asset-3yr-wf 3 0 9   (2023-26 chain)
#        ./run_e29.sh 3.29-qrdqn-3asset-wf     4 0 9   (2024-26 chain)
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

EXP="${1:?exp name}"; TY="${2:?train-years}"; LO="${3:?seed lo}"; HI="${4:?seed hi}"
DATA="data/crypto_btc_eth_sol_processed.csv"
COMMON="--algo qrdqn --discrete \
  --train-years $TY --decision-freq 30 --data-path $DATA --walkforward \
  --reward-mode btc_log_dd --dd-penalty-lambda 0.15 --exp $EXP"

echo "=== E.29 QR-DQN  exp=$EXP  train_years=$TY  seeds=$LO..$HI  $(date -u +%FT%TZ) ==="
for SEED in $(seq "$LO" "$HI"); do
  echo "--- seed $SEED train  $(date -u +%T) ---"
  python -m finrl_x.train $COMMON --total-timesteps 15000 --seed "$SEED" >/dev/null 2>&1
  echo "--- seed $SEED backtest $(date -u +%T) ---"
  python -m finrl_x.backtest --algo qrdqn --discrete \
    --train-years "$TY" --decision-freq 30 --data-path "$DATA" --walkforward \
    --exp "$EXP" --seed "$SEED" 2>&1 | grep -E "BTC stack|BTC MaxDD|walk-forward" || true
done
echo "=== done $EXP  $(date -u +%FT%TZ) ==="
