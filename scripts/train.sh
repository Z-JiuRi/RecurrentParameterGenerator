# !/usr/bin/env bash

configid=4

LOG_DIR=exps/mamba/dit/$configid # transformer mamba
mkdir -p "$LOG_DIR"

cfg_path=configs/mamba/dit/$configid.yaml

TS=$(date +%Y%m%d_%H%M%S)
NOHUP_LOG="$LOG_DIR/$TS.log"

nohup python main_zxd.py \
  --mode train \
  --config $cfg_path \
  > "$NOHUP_LOG" 2>&1 &

PY_PID=$!

echo "Started training"
echo "  PID       : $PY_PID"
echo "  nohup log : $NOHUP_LOG"

sleep 2
tail -f "$NOHUP_LOG"