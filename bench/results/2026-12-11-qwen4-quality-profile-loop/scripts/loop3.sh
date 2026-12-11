#!/bin/sh
cd /workspace/qwen4-bench/loop
./run.sh i13-lanecell0 --mode decode --set STRATA_ATTN_LANECELL=0
./run.sh i14-kvprefetch0 --mode decode --set STRATA_KV_PREFETCH=0
./run.sh i15-q38long0 --mode decode --set STRATA_SELECT_LONG=0 --set STRATA_QSA_ROWS=0 --set STRATA_SCORES_THREAD=0 --set STRATA_KV_PREFETCH=0
./run.sh i16-mergev2-0 --mode decode --set STRATA_ATTN_MERGE_V2=0
./run.sh i17-base-dec --mode decode
