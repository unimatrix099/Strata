# Item 2: more requests at once - stopped at the gate (2026-12-10)

Plan: `docs/QWEN4_TWO_GPU_PLAN.md`, item 2. Balanced, MTP configured, two replicas (one engine per card, card 0 with
`--vram-reserve 3072`), `--max-ctx 32768`, `conc.py` (C concurrent greedy 384-token requests, 2 repetitions, median),
`go.sh NAME SLOTS REPLICAS "C list"`.

## The server gate (fixed, behaviour unchanged unless asked)

The server dropped `--parallel` for Qwen4 because `qwen4_family.parallel_offered()` asks only the installed engine's
version. Now (`serve/qwen4_kind.py` `_parallel_ok`) a start that asks explicitly for more than one request (config key
`"parallel": N` or `--parallel N` in `args`) also gets it when the config's own engine says `parallel=1` to
`--features`. A config that asks for nothing is unchanged and the engine is not asked.

## Result (total tok/s; `matrix.txt`)

| slots per card | 1 request | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 1 (today) | 90.0 | 204.2 | 202.0 | 207.4 | 229.2 |
| 2 | 87.2 | 205.4 | 232.6 | 236.6 | 242.3 |
| 4 | 70.4 | 153.3 | 210.2 | 263.6 | 272.7 |
| 8 | 42.8 | 78.8 | 121.4 | 144.3 | 57.8 |

Gate: at 8 requests at least 1.5x today (311 tok/s) and a single request not more than 5 % slower. **Missed**: the best
at 8 requests is 263.6 (1.27x, 4 slots), and with 4 slots a lone request drops from 90 to 70 tok/s (no MTP: the batch
loop runs MTP only for a request that arrives while no slot decodes, and the server sends lone requests as batch
requests). 8 slots collapse (16 requests: 57.8 tok/s).

## Why it falls short of the engine's self-test

- Card 1 alone, 4 slots, through the server: 160.5 / 165.7 tok/s at 4 / 8 requests, against 189 in the engine's own
  `--par-test` (no server, no prompts between steps). The server path keeps about 85 % of it.
- Card 0 is the display card: with slots its experts go further into RAM (1,143 of 10,240 with one slot, 1,712 with
  8 slots), so it gives about 100 tok/s of the 264.
- Tokens: batch slots give valid greedy outputs that differ from a lone run at near-ties (item 0), so this mode is
  not byte-identical to one request alone in any case.

## What remains usable

2 slots per card: +14 % in total at 4-16 requests (233-242 against 202-229), a lone request -3 % (87.2 against 90.0,
within the 5 % bound). Not byte-identical to one request alone (near-ties, item 0). Left off by default; the owner's
choice. To turn it on: `"parallel": 2` in the replica config.
