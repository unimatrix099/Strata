#!/bin/sh
cd /workspace/qwen4-bench/loop
./run.sh L-base --mode long
./run.sh L-kvfp16 --mode long --arg "--kv fp16"
