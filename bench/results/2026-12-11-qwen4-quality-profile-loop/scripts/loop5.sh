#!/bin/sh
cd /workspace/qwen4-bench/loop
LC="--set STRATA_ATTN_LANECELL=0"
./run.sh p1-pf12k --mode prefill $LC
./run.sh p2-pf4k --mode prefill $LC --arg "--prefill 4096"
./run.sh p3-pf3k --mode prefill $LC --arg "--prefill 3072"
./run.sh p4-pf5k --mode prefill $LC --arg "--prefill 5120"
./run.sh p5-pf6k-b --mode prefill $LC --arg "--prefill 6144"
