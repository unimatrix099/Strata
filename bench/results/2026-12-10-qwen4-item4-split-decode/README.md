# Item 4: Ultra across both cards - probe missed the gate, stopped (2026-12-10)

Plan: `docs/QWEN4_TWO_GPU_PLAN.md`, item 4, step 2 (probe with Balanced, no download). Gate: decode through the layer
split at least 85 % of single-card decode.

## Probe

One process (`--pipe-part split --pipe-front 0 --pipe-split 22`, `split.sh` in the prompt-pipeline folder): the
prompt through the pipeline, then plain greedy decode token by token: card 0 runs layers [0, 22) of the token and
writes its streams (32 KB) to pinned memory, card 1 reads them and runs layers [22, 40) and the head. Each card keeps
the state of its own layers, so nothing else crosses. `p4096.ids`, 200 tokens, second run:

| | plain decode | tokens |
|---|---|---|
| card 1 alone (`run.sh ref`, NOMTP) | 95.0 tok/s | reference |
| card 1 alone inside the two-engine process (`STRATA_SPLIT_MODE=1`) | 94.4 | identical |
| card 0 alone, full model (`--device 0`) | 93.3 | identical |
| **through the split** | **57.2** (card 0 part 8.8 ms, card 1 part 8.7 ms per token) | identical |

57.2 / 95.0 = **60 %**, under the 85 % gate.

## Why (rocprofv3, 512-token prompt)

- Through the split, in 1 s (about 47 tokens): one host thread, 58,737 kernel launches (about 1,250 per token)
  taking 653 ms in `hipLaunchKernel` (11 us each); each GPU busy about 0.48 s of the last 1.5 s. The decode is bound by
  the host launching kernels one card after the other, not by the cards.
- Card 1 alone: about 1,280 launches per token at 7 us each (profiled), GPU busy 59 % of the time; there the launches
  overlap with the card's work.
- Not the cause: the PLE reader of the front (memory map against the direct reader with its I/O thread: same 57 tok/s),
  card 0 itself (93 tok/s alone), the process (94 tok/s for card 1 alone in it).

## What could pass it (not built)

The decode of each part would have to stop costing a host launch per kernel: capture the part-mode decode in graphs
(an empty kernel costs 2.85 us in a graph on this card, item 3), or launch the two halves from two host threads with
a device-side wait. Both are engine work of their own, and the gain would be accuracy only (Ultra: 97.6 % against
96.8 % next-token agreement, the pack's numbers). Per the plan the item stops here; the Ultra pack was not downloaded.
Ultra on one card (part of its experts in RAM) is what the stock engine already does.
