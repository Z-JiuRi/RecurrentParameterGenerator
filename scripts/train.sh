# !/usr/bin/env bash


LOG_DIR=exps/mamba/unet/6
mkdir -p "$LOG_DIR"

cfg_path=configs/mamba/unet/6.yaml

TS=$(date +%Y%m%d_%H%M%S)
NOHUP_LOG="$LOG_DIR/$TS.log"

nohup python main.py \
  --mode train \
  --config $cfg_path \
  > "$NOHUP_LOG" 2>&1 &

PY_PID=$!

echo "Started training"
echo "  PID       : $PY_PID"
echo "  nohup log : $NOHUP_LOG"

# sleep 5
# tail -f "$NOHUP_LOG"