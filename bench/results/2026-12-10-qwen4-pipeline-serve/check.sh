#!/bin/sh
# check.sh: the token check of the layer pipeline (plan item 1e).  Exit 0 only if every comparison is identical.
#  1. engine, one process: ref (card 1 alone) against --pipe-part one (card 0 front, split 22) on the 4K / 16K / 32K prompts, MTP on
#  2. server: pipe_serve.py on card 1 alone and with --pipe-front 0 (long prompts, a 3-turn conversation with long turns, two short prompts), texts compared
set -e
H=$(cd "$(dirname "$0")" && pwd)
P=/workspace/qwen4-bench/pipe
cd $P
bad=0
for n in 4096 16384 32000; do
  sh $H/../2026-12-10-qwen4-two-card-prompt-pipeline/run.sh ref $n > /dev/null
  sh $H/../2026-12-10-qwen4-two-card-prompt-pipeline/one.sh $n 22 > /dev/null
  if [ "$(grep '^ids' ref-$n.log | sort -u)" = "$(grep '^ids' one-$n-22.log | sort -u)" ] && [ -n "$(grep '^ids' ref-$n.log)" ]; then echo "engine $n: identical"; else echo "engine $n: DIFFERENT"; bad=1; fi
done
cd $H
./serve.sh single 8085 > /dev/null
./serve.sh pipe 8085 --pipe-front 0 --pipe-split 22 --pipe-min 2048 > /dev/null
/workspace/Strata/.venv/bin/python pipe_serve.py --diff single pipe || bad=1
exit $bad
