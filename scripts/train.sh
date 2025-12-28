# !/usr/bin/env bash

configid=6

LOG_DIR=exps/transformer/unet/$configid
mkdir -p "$LOG_DIR"

cfg_path=configs/transformer/unet/$configid.yaml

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