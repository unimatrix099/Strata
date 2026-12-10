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
