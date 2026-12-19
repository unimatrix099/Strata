#!/usr/bin/env bash
# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) production server: Strata standalone engine, 2x RX 7900 XTX (HIP).
# Usage: ./nemochonk.sh start|stop|status|run      (OpenAI-compatible: http://<host>:$PORT/v1/chat/completions)
# Layout: card 1 (no display) runs the model, card 0 (PCI 0a, drives the monitors) only holds experts and keeps
# PEER_RESERVE_GB of VRAM free for the desktop. Built-in MTP drafter on.
# DENSE_Q8=1 holds the dense weights as Q8_0 (72 -> 102 tok/s, same scores on our quality checks; 0 = original BF16).
# MTP_HEAD_ROWS: the drafter picks among the first N vocabulary rows (131072 = +2%, same acceptance; 0 = full vocabulary).
# CHUNK: prompt chunk size, pinned (auto falls to 256 = ~35% slower prompts when VRAM is still busy at start).
# Env: PORT (8080), HOST (0.0.0.0), CTX (131072), MODEL, MTP (1), PEER_RESERVE_GB (1.5), REASONING (high), EXTRA (more engine args)
D=/workspace/strata-prod/nemochonk
BIN=$(readlink -f "$D/bin/current")   # bin/current -> the installed build
source /workspace/mroc_llama_workspace/rocm-env.sh
MODEL=${MODEL:-/workspace/mroc_llama_workspace/llm-rig/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}
PORT=${PORT:-8080}; HOST=${HOST:-0.0.0.0}; CTX=${CTX:-131072}
ARGS=(--model "$MODEL" --port "$PORT" --host "$HOST" --served-model-name mistral-5-nano
      --gpu-ids 1 --peer-device 0 --peer-reserve-gb "${PEER_RESERVE_GB:-1.5}"
      --mtp "${MTP:-1}" --mtp-head-rows "${MTP_HEAD_ROWS:-131072}" --dense-q8 "${DENSE_Q8:-1}" --ctx "$CTX" --chunk "${CHUNK:-1024}" --cpu-threads 12
      --temp 1.0 --top-p 1.0 --min-p 0.005 --reasoning "${REASONING:-high}" $EXTRA)
alive() { ps -eo stat,comm | awk '($2 ~ /^strata-nemoc/) && $1!~/^Z/{f=1} END{exit !f}'; }
case "${1:-status}" in
  run)   exec "$BIN" "${ARGS[@]}" ;;
  start) alive && { echo "already running"; exit 0; }
         setsid nohup "$BIN" "${ARGS[@]}" > "$D/server.txt" 2>&1 &
         sleep 2
         for i in $(seq 1 180); do curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q ok && { echo "ready on port $PORT"; exit 0; }
           alive || { echo "server died:"; tail -5 "$D/server.txt"; exit 1; }; sleep 1; done; echo "timeout"; exit 1 ;;
  stop)  pkill strata-nemoc; while alive; do sleep 0.5; done; echo stopped ;;
  status) alive && curl -s -m 3 "http://127.0.0.1:$PORT/health" || echo "not running" ;;
esac
