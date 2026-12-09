# Qwen4-35B-A3B on 2x RX 7900 XTX, against Qwen3.8-Flash-Next (Swift 1.5 IQ3_S) - 9 Dec 2026

Upstream state: `Niko1221/Strata` main 3c18849d1 (0.2.29 + 62 commits, engine 0.1.78), merged into the fork on branch
`merge-upstream-0.2.29` (c9a8b2818; 7 conflicted files, see the commit message).

## How Qwen4 runs on AMD

Qwen4-35B-A3B is a different engine program: the published `.strata` packs (Compact 11.49 GB, Balanced 22.64 GB, Ultra 28.08 GB) run on
`strata-q4-lite` (`engine/src/q4lite`, built with `-DQ4LITE_HIP=ON -DQ4LITE_HIP_ARCH=gfx1100`), one GPU per process (`--device`).
Plus the PLE table (`Qwen4-35B-A3B-PLE-Q4.gguf`, 11.5 GB, read from the drive/page cache, no VRAM) and the MTP draft layer (`Qwen4-35B-A3B-MTP.strata`).
Needs the merged tree's `terminal/serve` (the template uses `{% generation %}`; the 0.2.17 server refuses it) and a tokenizer folder made with
`strata_tokenizer.extract_hf(pre="qwen35")` from the four HF tokenizer files. Run configs here: qwen4-compact.json, qwen4-balanced.json.

## Results (same harness for every row: bench.py, 8 prompts x 3 reps x 384 tokens, greedy, thinking on, MTP on; 3x4.5K, 2x18K, 2x36K prompts)

| model / engine | GPUs | decode median (mean) tok/s | prompt 4.5K | 18K | 36K tok/s |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next Swift 1.5 IQ3_S, fork prod-1121c (before) | 2 | 111.3 (115.1) | 1,378 | 2,667 | 3,266 |
| same model, merged engine, STRATA_HIP_FAST_DEC=0 | 2 | 120.3 (129.5) | 1,359 | 2,806 | 3,562 |
| same model, merged engine, defaults (HIP_FAST_DEC on) | 2 | 58.8 - **GARBAGE OUTPUT** | 1,364 | 2,818 | 3,573 |
| **Qwen4-35B-A3B Balanced** (97.4% of experts on the card) | 1 | **122.2 (128.0)** | 2,249 | 2,152 | 1,939 |
| **Qwen4-35B-A3B Compact** (all experts on the card) | 1 | **161.2 (160.4)** | 2,422 | 2,330 | 2,278 |

Qwen4 vs Qwen3.8 (merged engine row): Balanced decode +2% median (one GPU against two); Compact +34%. Prompt speed: Qwen4 wins at 4.5K (+63-76%
vs the old engine), Qwen3.8 wins from 18K up (Qwen4 18K -23% / 36K -46% for Balanced), since Qwen3.8 reads a prompt on two cards.
Draft acceptance (MTP) dominates decode tok/s and is text dependent; single decode runs vary +-4%. Quality was NOT compared here (the pack's own
numbers: Balanced picks the original's next token 96.8%, Compact 89.3%; the IQ3_S Swift model was not scored against Qwen3.8's original).

## Upstream bug found: STRATA_HIP_FAST_DEC=1 (a gfx11 default in current upstream) breaks Qwen3.8 Swift IQ3_S decode on gfx1100

Output is token noise from the first token (draft acceptance 2/91), decode ~58 tok/s. Pure upstream 3c18849d1 (no fork code) does the same, so it
is not the merge. Bisect (runvars*.log): STRATA_GFX11_DEFAULTS=0 and STRATA_HIP_FAST_DEC=0 each fix it; HC_Q8=0, the expert/EXPDEC group, the GDN group and
the 10 misc switches do not. HIP_FAST_DEC turns on `rdna_gr` (fused_gr.cu) and `rdna_mmvq`. The engine log also prints
"hc: the rdna read differs from the plain read on this card - not used". Set `"STRATA_HIP_FAST_DEC": "0"` in the production config before installing the merged engine.
Qwen4 on strata-q4-lite is not affected (its answers are correct, e.g. capital of France; 139 tok/s on a short chat).

## Profile of Qwen4 Balanced decode (strata-q4-lite CLI, STRATA_Q4_PROFILE=1, MTP K=2, 1 GPU; prof-*.txt, prof.sh)

Plain decode 65 tok/s (15 ms/token); with MTP 94 tok/s, 2.25 tokens per 20.1 ms verify window (acceptance 80% / 59%). Verify window by part:
moe_routed 4.1 ms (20%), hc_pre 5.4 (26%), gdn 3.8 (18%), router_shared 2.5 (12%), attn 2.1 (10%), hc_final 1.2 (6%), ple 1.1 (5%), embed 0.4.
Expert reads are ~2x off the bandwidth ideal; the rest is per-layer fixed cost (hc_pre ~68 us per call, gdn ~126 us per layer), not bandwidth.
Tried (single runs, +-3% noise): STRATA_Q4_GRAPH=1 (+2.5%), +ONE_STREAM (+3%), ONE_STREAM alone (+0.7%), STRATA_RDNA23=1 forced on the XTX with a local
patch to its card guard (plain +4%, MTP +0..5%, same text) - none is a lever; the patch was not kept. q4-lite has no multi-GPU option (no layer split).

## Using both GPUs for Qwen4: data-parallel replicas (conc.py, qwen4-balanced-rep2.json)

`"gpu": [1, 0], "replicas": 2` runs one strata-q4-lite per card, requests go to the least busy one. Balanced needs `--vram-reserve 3072`: with the default reserve
the replica on the display card (GPU 0) dies at start ("ling32: no memory for the split activations"); with it 1,143 of 10,240 experts sit in pinned RAM.
Greedy 384-token requests, 2 reps: 1 stream 109 tok/s; 2 concurrent streams 201 tok/s aggregate (107 each, 1.85x); 4 concurrent 203 tok/s (queued, 2 replicas full).
No single-stream gain. strata-q4-lite has no layer split; --split-serve is documented as slower than a layer split on two alike cards.
