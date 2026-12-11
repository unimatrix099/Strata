Verify-window cost by width, one RX 7900 XTX (card 1), Balanced, 4K prompt, 12 windows each.
Run: STRATA_Q4_GRAPH=1 STRATA_Q4_ONE_STREAM=1 ./win.sh 1

bench: plain decode step 9.563 ms
bench: window N=2: 12.971 ms
bench: window N=3: 14.654 ms
bench: window N=4: 19.239 ms
bench: window N=5: 17.390 ms
bench: window N=6: 19.249 ms
bench: window N=8: 22.513 ms
bench: window N=12: 29.729 ms
bench: window N=16: 46.274 ms

See docs/QWEN4_TWO_GPU_DECODE_OPTIONS.md
