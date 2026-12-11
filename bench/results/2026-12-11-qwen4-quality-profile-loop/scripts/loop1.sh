#!/bin/sh
cd /workspace/qwen4-bench/loop
./run.sh base-a
./run.sh base-b
./run.sh i01-q4opt --set STRATA_Q4_OPT=1
./run.sh i02-split22 --arg "--layer-split 22"
./run.sh i03-split18 --arg "--layer-split 18"
./run.sh i04-hitmin --set STRATA_PIPELINE_THETA=- --set STRATA_PIPELINE_HIT_MIN=0.35
./run.sh i05-lazy --set STRATA_PIPELINE_LAZY_CHAIN=1
./run.sh i06-minp05 --arg "--spec-min-p 0.5"
./run.sh i06-minp085 --arg "--spec-min-p 0.85"
./run.sh i07-spec2 --arg "--spec 2"
./run.sh i07-spec4 --arg "--spec 4"
./run.sh i08-kvfp16 --arg "--kv fp16"
./run.sh i09-fastdec --set STRATA_HIP_FAST_DEC=1
./run.sh i10-pf8k --arg "--prefill 8192"
./run.sh i10-pf16k --arg "--prefill 16384"
./run.sh i11-cpushare0 --set STRATA_PREFILL_CPU_SHARE=0
./run.sh i12-f16kq --set STRATA_PF_F16_KQ=1
