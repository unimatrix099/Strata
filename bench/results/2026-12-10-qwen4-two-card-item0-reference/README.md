# Item 0: what the two divergences are (2026-12-10)

Plan: `docs/QWEN4_TWO_GPU_PLAN.md`, item 0. Card 1, Balanced pack, greedy. Probe switch: `STRATA_DIVERGE_PROBE=1`
(new, diagnostic only, off by default; in `q4_main.cpp` for `--ids-file ... --mtp` and in `q4_batch.hpp` for `--par-test`).

## Result: both are near-ties, not errors

**MTP against plain decode, `p4096.ids`, 400 tokens** (`mtp-vs-plain-4096-probe.log`). First difference at token 290
(plain 15756, MTP 364). The plain run's logits at that position:

| path, same (plain) history | top 1 | top 2 | gap |
|---|---|---|---|
| one-token step (plain path) | 15756 23.15674 (p 0.195) | 364 23.11998 (p 0.188) | 0.037 |
| 3-row verify window, row 0 | 15756 23.15673 | 364 23.12000 | 0.037 |

The verify window gives the same logits as the plain step to 2e-5 on the same history and the same top token. The
MTP run picks 364 because its history (the K/V and GDN state of tokens 0..289) was written by verify windows, which
round differently; over 290 tokens that moves a 0.037 gap.

**Batch slots against the lone run, 8 slots, `prompts8.txt`, 200 tokens** (`par-test-8-probe.log`). Logits of the lone
run at the first difference:

| prompt | token | lone choice | batch choice | gap | batch choice's rank |
|---|---|---|---|---|---|
| 1 | 73 | 42 | 11 | 0.006 | 2 |
| 3 | 170 | 1484 | 7836 | 0.0003 | 2 |
| 4 | 44 | 2528 | 18676 | 0.086 | 3 |
| 7 | 129 | 84582 | 14 | 0.100 | 2 |

Same speed as before: 205.5 tok/s in total against 94.1 lone; 4 / 8 identical.

## What this means for the later items

- The reference is per mode: an MTP change is compared with a stock MTP run, a batch change with a stock batch run,
  a plain change with a stock plain run. Comparing across modes only shows these ties.
- A difference against the reference of the same mode is a failure. A difference between modes is reported with the
  probe's gap; a gap above 0.15 logits or a chosen token below rank 3 would be looked at as a possible error (none seen).
- Batch slots (item 2) are not blocked: their outputs are valid greedy paths that differ from the lone run at
  near-ties. Whether serving with slots is acceptable is a choice for the owner (same answer quality, not the same
  bytes as one request alone).
