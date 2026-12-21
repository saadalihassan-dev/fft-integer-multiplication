| Digits | Naive (ms) | Karatsuba (ms) | FFT (ms) | Built-in `*` (ms) |
|---:|---:|---:|---:|---:|
| 100 | 0.136 | 0.166 | 0.048 | 0.000 |
| 300 | 1.015 | 1.040 | 0.088 | 0.002 |
| 1,000 | 17.059 | 10.537 | 0.254 | 0.016 |
| 3,000 | 181.991 | 74.171 | 0.750 | 0.094 |
| 10,000 | 3,093.508 | 816.999 | 3.319 | 0.717 |
| 30,000 | 22,563.612 | 3,787.891 | 7.547 | 3.904 |
| 100,000 | — | 20,604.712 | 29.534 | 25.639 |
| 300,000 | — | — | 86.058 | 163.498 |

FFT stage profile at 100,000 digits (one run):

| Stage | Time (ms) |
|---|---:|
| Convert int → base-1000 digits (divmod loop) | 1,496.004 |
| Convert second operand (same) | 1,504.680 |
| Convert int → base-256 digits (int.to_bytes) | 0.165 |
| Convert second operand (same) | 0.150 |
| FFT convolution (base 256) | 25.028 |
| Carry propagation | 6.992 |
| Convert back (int.from_bytes) | 0.067 |
| Convert back via base-1000 Horner (for contrast) | 2,069.862 |
