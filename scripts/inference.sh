# !/usr/bin/env bash

configid=2

LOG_DIR=exps/transformer/unet/$configid # transformer mamba
mkdir -p "$LOG_DIR"

cfg_path=exps/transformer/unet/$configid/logs/config.yaml

TS=$(date +%Y%m%d_%H%M%S)
NOHUP_LOG="$LOG_DIR/$TS.log"

nohup python main.py \
  --mode inference \
  --config $cfg_path \
  > "$NOHUP_LOG" 2>&1 &

PY_PID=$!

echo "Started inference"
echo "  PID       : $PY_PID"
echo "  nohup log : $NOHUP_LOG"

sleep 5
tail -f "$NOHUP_LOG"