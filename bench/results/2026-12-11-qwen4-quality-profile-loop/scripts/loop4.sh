#!/bin/sh
cd /workspace/qwen4-bench/loop
LC="--set STRATA_ATTN_LANECELL=0"
./run.sh c1-lc-pf8k $LC --arg "--prefill 8192"
./run.sh c2-lc-fp16 --mode decode $LC --arg "--kv fp16"
./run.sh c3-lc-q4opt --mode decode $LC --set STRATA_Q4_OPT=1
./run.sh c4-lc-spec4 --mode decode $LC --arg "--spec 4"
./run.sh c5-lc-minp05 --mode decode $LC --arg "--spec-min-p 0.5"
./run.sh c6-lc-theta0 --mode decode $LC --set STRATA_PIPELINE_THETA=0
./run.sh c7-lc-theta02 --mode decode $LC --set STRATA_PIPELINE_THETA=0.2
./run.sh c8-lc-pf6k --mode prefill $LC --arg "--prefill 6144"
./run.sh c9-lc-pf10k --mode prefill $LC --arg "--prefill 10240"
