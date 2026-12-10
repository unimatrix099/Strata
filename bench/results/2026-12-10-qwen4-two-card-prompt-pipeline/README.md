# Qwen4-35B-A3B on two cards: prompt pipeline (proof of concept)

2026-12-10, 2x RX 7900 XTX (gfx1100, PCIe 3.0 x8), ROCm 7.9, `strata-q4-lite`, Balanced pack, MTP `--spec 2`,
prompt chunks of 1024 tokens, greedy.

## What it does

A prompt is read in chunks. Chunk k+1 needs chunk k only layer by layer, so the 40 layers can be cut in two:

- card 0 runs layers [0, L) of every chunk and passes the residual streams (N x 4 x 2048 floats) on;
- card 1 runs layers [L, 40), the head and the MTP drafter's read of that chunk, while card 0 is on the next chunk;
- after the last chunk card 0 sends its state of layers [0, L) (GDN state, conv history, KV cells, indexer state,
  PLE conv history); card 1 imports it and decodes alone with the stock MTP path.

The arithmetic is the stock engine's: same kernels, same order, the streams and the state are copied bit for bit.

## Results (warm run; the prompt time includes the drafter's read and the state hand-over)

| prompt | one card | two cards, L = 22 | gain | decode one card | decode two cards | 200 tokens |
|---|---|---|---|---|---|---|
| 4,096 | 1.68 s (2,436 tok/s) | 1.25 s (3,274 tok/s) | 1.34x | 114.9 tok/s | 115.0 tok/s | identical |
| 16,384 | 7.31 s (2,240 tok/s) | 4.35 s (3,766 tok/s) | 1.68x | 121.7 tok/s | 122.7 tok/s | identical |
| 32,000 | 15.67 s (2,042 tok/s) | 8.83 s (3,625 tok/s) | 1.78x | 114.4 tok/s | 110.3 tok/s | identical |

Split point on the 16K prompt: L = 18: 4.85 s, 20: 4.53 s, 22: 4.35 s, 24: 4.84 s.
State hand-over: 76 MiB / 0.08 s at 4K, 206 MiB / about 0.45 s at 16K, about 0.4 GiB / 0.7 s import at 32K
(a host vector and a fifo today).

Also measured and dropped: decoding through the split (one hop per token, eager path) gives 53 tok/s plain
against 89 tok/s on one card. Decode stays on one card.

## How it is built

- `Q4Engine::forward_part(ids, N, l0, l1, h_in, h_out)`: layers [l0, l1) of a chunk.
- `Q4Engine::export_state / import_state`, `Mixers::export_layers / import_layers`: fp16 KV only.
- `Q4Engine::set_pipe_source(fd, split, tokens)`: the receiving side; `forward()` then reads its input streams from
  the fifo, so the stock drivers (`spec_generate_greedy`) run unchanged.
- `strata-q4-lite --pipe-part ref|a|b --pipe-fifo PATH --pipe-split L`: the two-process harness (`run.sh`).
  Nothing changes without these flags (stock run rechecked: 121 tok/s, IDENTICAL).

## Not done yet

- Two processes and a fifo, not one engine with two devices; no `--serve` integration.
- A second turn of the same conversation: card 0 has no state for the generated tokens; the state of layers [0, L)
  has to go back (or card 0 has to follow the decode).
- Both processes load the whole pack; card 0 needs only layers [0, L).
- The hand-over can shrink: send the KV cells of finished chunks while the pipeline runs, pinned buffers, no fifo.
- First (cold) run is slower on both sides (kernel warm-up); numbers above are the second run.

## Second pass (same day): hand-over with the chunks, chunk size, decode on two cards

**Hand-over.** The K / V cells of a chunk in layers [0, L) now travel with that chunk; only the small rest (GDN state,
indexer state, PLE history: 38-55 MiB) goes at the end. Warm runs, L = 22, tokens identical to one card in all three:

| prompt | one card | two cards before | two cards now | gain |
|---|---|---|---|---|
| 4,096 | 1.68 s | 1.25 s | 1.26, 1.27 s | 1.33x |
| 16,384 | 7.31 s | 4.35 s | 4.31, 4.34 s | 1.69x |
| 32,000 | 15.67 s | 8.83 s | 8.43, 8.46 s | 1.86x |

(two runs each; only the 32K prompt gained from the change, the other two are within run-to-run spread)

Both stages are now about equally busy (16K: card 0 3.70 s, the whole prompt 4.31 s), so this is close to what two
stages can give: N chunks take about (N + 1) half-steps.

**Chunk size.** 1024 stays the best for both. 4K prompt: 512-token chunks 1.98 s on one card / 1.31 s on two;
2048-token chunks 1.74 s / 1.56 s. 16K prompt with 2048-token chunks: 9.44 s / 4.70 s.

**Decode on two cards, one stream.** Measured on the 4K prompt (400 tokens): draft acceptance 0.66-0.69 at step 1,
0.44-0.46 at step 2, 0.25 at step 3; a verify round costs 13.8 / 15.6 / 20.2 ms for 2 / 3 / 4 rows, the drafter 2.2 / 3.6 /
4.9 ms. K = 2: 104 tok/s, K = 3: 81 tok/s. A second card that checks the drafter's second choice can add at most
about 0.2 tokens per round (+10 %) and has to replay the accepted tokens it did not see (about 1.8 ms per row): no net
gain. Not built.

**Decode on two cards, several requests.** Two replicas: 95 tok/s with 1 request, 176-210 with 2, 191-213 with 4,
207-211 with 8. The server leaves `--parallel` out for Qwen4 ("the engine does not take --parallel"), so each card
runs one request at a time and the total stops at about 210 tok/s.

**Seen on the way (stock path, not the pipeline):** on the 4K prompt the MTP run and the plain greedy run of the
same binary differ from token 290 on (plain 15756, MTP 364). The short prompt of the 12-09 runs is IDENTICAL.
Not looked into.
