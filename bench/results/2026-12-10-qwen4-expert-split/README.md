# Qwen4-35B-A3B: can the experts be split over two cards for one answer?

2026-12-10, 2x RX 7900 XTX (PCIe 3.0 x8), Balanced. Measurement only, nothing built. Answer: no, it would be slower.

## Share of the routed experts in one decode pass (`prof.sh`, plain decode, 127 passes)

| Part | ms per pass (profile mode) | Share |
|---|---|---|
| hc_pre + hc_final (residual streams) | 4.35 | 28.2 % |
| gdn | 2.93 | 19.0 % |
| moe_routed (the 8 routed experts) | 2.28 | 14.8 % |
| router + shared expert | 2.20 | 14.3 % |
| attn | 1.99 | 12.9 % |
| ple + embed + head | 1.67 | 10.8 % |

Profile mode waits after each part, so the pass takes 15.4 ms instead of 9.6 ms; the shares are indicative.
Routed experts: about 15 % of a pass, 35-57 us per layer (40 layers).

## Cost of one round trip to the other card (`roundtrip.hip`)

Send the layer input (4 x 2048 floats) to the other card, run one small kernel, bring 2048 floats back:

| | us |
|---|---|
| kernel + wait on one card | 23 |
| round trip through pinned host memory | 94 |
| round trip with direct card-to-card copies | 67-72 |

## Result

- Experts of one layer are independent of each other, but layer N+1 needs the sum of layer N's experts. A split needs one round trip per layer per token: 40 x 67-94 us = 2.7-3.8 ms.
- The most a perfect split can save is half of the routed-expert time: about 0.7-1.1 ms per pass.
- Net: a 9.6 ms pass would become about 11.5-12.5 ms.
