#!/bin/sh
# waits for get-qwen4-gguf.sh (DEST/.complete), then writes the trunk view, the pack and the MTP drafter runtime (docs/QWEN4_35B.md sections 2 and 9)
D=/workspace/Strata/Strata-data/models/qwen4-gguf
until [ -f $D/.complete ]; do sleep 30; done
P=/workspace/Strata/.venv/bin/python
set -e
cd $D
FIRST=$(ls *UD-Q4_K_M*.gguf | sort | head -1)
LAST=$(ls *UD-Q4_K_M*.gguf | sort | tail -1)
MTP=$(ls MTP/mtp-*Q8_0*.gguf | head -1)
ln -sf "$FIRST" q4km-first.gguf; ln -sf "$LAST" q4km-ple.gguf; ln -sf "$MTP" mtp.gguf   # stable names for runq4.sh (the PLE table is in the last shard)
echo "first $FIRST, ple $LAST, mtp $MTP"
cd /workspace/merge0229/terminal
$P tools/qwen4_split_gguf.py --gguf $D/q4km-first.gguf --out $D/qwen4-35b-a3b-trunk40.gguf
echo "$(date +%T) trunk done"
$P tools/iq_pack.py --gguf $D/qwen4-35b-a3b-trunk40.gguf --out $D/pack-trunk40 --compat-bf16
echo "$(date +%T) pack done"
$P tools/mtp_qwen4_rt.py --gguf $D/mtp.gguf --out $D/mtp-rt
echo "$(date +%T) mtp done"
echo CONVERTED
