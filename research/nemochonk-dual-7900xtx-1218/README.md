# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on 2x RX 7900 XTX

2026-12-18. Branch `nemochonk-amd-2gpu` = RubenTorney `feat/nemochonk-nano-95b` at 545158e5b (upstream PR #10138)
+ carrotciallo's HIP build commit (upstream PR #10173) + the commits described here.

## Box and model

- 2x RX 7900 XTX 24 GB (gfx1100, PCIe 3.0 x8 each), Ryzen 9 5950X, 125 GiB DDR4, ROCm 7.15 (TheRock).
  HIP device 0 drives the monitors; device 1 is free.
- Model file: `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`, `...-MXFP4.gguf` (59.9 GB): original MXFP4 experts,
  BF16 dense weights, MTP head embedded.

## Build

    source rocm-env.sh
    cmake -S engine/src/nemochonk -B build-nc -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DNEMOCHONK_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_PREFIX_PATH=$ROCM_PATH
    ninja -C build-nc strata-nemochonk nc_unit_test && ./build-nc/nc_unit_test     # ALL UNIT TESTS: PASS

## Review of the two PR branches

Read before running: the engine is a standalone binary (14K lines at the HIP PR, 28K at the engine PR head).
No process spawning, no outbound network, no dlopen. It listens only where `--host/--port` say (default 127.0.0.1).
It writes `--dump-taps` files when asked and an expert profile `<model>.eprof` next to the model (`--expert-profile off` stops that).

## Changes on this branch

1. **The engine PR head did not build with HIP** (the HIP PR is 114 commits behind it). Fixed: a stub for the CUDA
   virtual-memory API (`--elastic` reports unsupported), the IQ lookup tables for device code.
2. **Wrong output on HIP at the PR head: zero expert output in prompts.** The 64-token grouped MXFP4 expert kernels
   are WMMA code with empty bodies on HIP, but the engine chose them whenever a device reports sm >= 80, and a
   7900 XTX reports sm_110. Every VRAM expert of a prompt chunk of 32+ tokens contributed zero. `nc_unit_test`
   showed it (cos = 0.0). HIP now keeps the SIMT grouped kernels. On a 3.2K-token prompt: 266 -> 656 tok/s on one
   card, and the summary became faithful to the document.
3. `nc_unit_test` prints the name of a failing suite.
4. `--peer-reserve-gb F`: VRAM kept free on the peer card. The display card needs room for the desktop
   (with the default 0.375 GiB it sat at 99.7% VRAM).
5. `--dense-q8 1`: BF16 dense GGUF weights are re-quantized to Q8_0 at load (see below). Default off.

## Measurements

Real text through the HTTP server (`harness/bench.py`): 4 generation prompts x 256 tokens, greedy and sampled
(temp 1.0), reasoning off; prompts are fresh documentation text of about 1K / 5K / 20K tokens.

| Configuration | Greedy tok/s | Sampled tok/s | Prompt tok/s (5K-20K) |
|---|---:|---:|---:|
| 1 card (engine `--bench`, synthetic) | 39 | - | 520-750 |
| 2 cards, pipeline (`--gpus 2`), synthetic | 43 | - | 1,260-1,290 |
| 2 cards, peer (`--gpu-ids 1 --peer-device 0`) | 56.2 | 56.8 | 1,600-1,650 |
| peer + MTP | 72.1 | 68.8 | 1,470-1,570 |
| pipeline + MTP | 56.7 | 54.8 | 1,110-1,160 |
| **peer + MTP + `--dense-q8 1`** | **101.7** | **96.6** | 1,570-1,630 |
| production script (ctx 131072, peer reserve 1.5 GiB) | 97.3 | 94.2 | 1,530-1,580 |
| peer + `--dense-q8 1`, no MTP (quick bench) | 83.5 | - | 1,370-1,730 |
| peer, Unsloth UD-Q4_K_XL file, no MTP (quick bench) | 83.5 | - | 1,310-1,720 |

No effect (peer + MTP, quick bench, 71-73 tok/s each): `--peer-direct 1`, `--mtp-depth 2`, `--lookup 3`,
`--cpu-threads 8/16`.

For scale: llama.cpp (Unsloth prebuilt b13171-mix-8dc11a8, ROCm, experts in RAM + 16 GB GPU cache, untuned) gave
18-26 tok/s on the same file.

### Why `--dense-q8`

`results/profile-peer-bf16-400tok.txt`: in peer mode the token time (17.6 ms) is all GPU kernel time on the main
card, and 58% of it is the BF16 dense GEMV. That kernel already runs at 500-800 GB/s, i.e. at the card's memory
bandwidth: about 5 GB of dense weights are read per token. The LM head is another 10%, the experts 15%.
Fewer bytes is the only lever, and the engine already has a path for K-quant dense weights (int8 weights, int8
activation image). `--dense-q8` puts the BF16 dense weights of an MXFP4 file on that path; the experts are untouched.
It also frees 3.6 GiB on the main card (37% instead of 30% of the experts fit there).

### Correctness and quality

- Greedy, raw prompts, 64 tokens, against llama.cpp (`harness/greedy-cmp.py`): BF16 dense: 4 of 6 identical, the
  other two differ after 290 and 128 characters. With `--dense-q8`: 1 of 6 identical, others diverge earlier
  (Q8_0 is a different precision, so greedy text is not expected to match).
- `harness/quality.py` (30 short questions): 29/30 with BF16 dense and with `--dense-q8`.
- `harness/quality2.py` (150 generated arithmetic problems): 100/150 with both (the same categories missed).
- MTP on/off changes greedy text late (after 400-900 characters) on 3 of 4 prompts: near-tie tokens.

These are small checks. No perplexity or KL measurement was made for `--dense-q8`.

## Production

`harness/nemochonk.sh start|stop|status` (installed as /workspace/strata-prod/nemochonk/nemochonk.sh): port 8080,
peer mode with the display card as the peer, MTP on, `--dense-q8 1`, ctx 131072, sampling defaults from the model
card (temp 1.0, top_p 1.0, min_p 0.005), reasoning effort high unless the request sets it.

### Unsloth UD-Q4_K_XL

Unsloth's file (53.4 GB) also keeps MXFP4 experts and ships the dense weights quantized (5.18 GiB on the card against
5.58 GiB with `--dense-q8`). Same speed as `--dense-q8` on the ggml-org file (83.5 tok/s without MTP), 29/30 on
`quality.py`. It has no embedded MTP head (a separate MTP file exists, not tested), so the ggml-org file with
`--dense-q8` stays the production choice.

### Profile with `--dense-q8` (no MTP)

`results/profile-peer-q8-400tok.txt`: 11.4 ms of kernel time per token over both cards: Q8 dense GEMV 4.3 ms,
experts 2.6 ms (both cards), LM head 1.0 ms, about 1,000 small launches per token for the rest.

## Not done / open

- Next levers after `--dense-q8`: fuse the many small per-layer kernels (about 1,000 launches per token), MTP draft cost.
- HIP versions of the 64-token grouped expert kernels (prompt speed).
- Unsloth UD-Q8_K_XL and the separate Unsloth MTP file: not measured.
- Vision (`--mmproj`) not tested here. `--elastic` cannot work on HIP.
- Server path only handles one request at a time.
