# FFT-Based Large Integer Multiplication

Multiplying two 100,000-digit numbers the schoolbook way takes ~10^10
single-digit multiplications. This project implements the FFT-based
algorithm that does it in O(n log n) — and benchmarks it honestly
against schoolbook multiplication, Karatsuba, and Python's own
built-in `*`.

**Headline result:** at 300,000 digits, the FFT implementation here
multiplies in **86 ms vs 163 ms** for Python's built-in `*` (~1.9×
faster), and ~700× faster than Karatsuba at 100,000 digits. Every
number in this README comes from `benchmark.py`, which verifies each
result against the built-in before timing it.

![Benchmark plot](results/benchmark.png)

## The idea in one paragraph

Multiplication of numbers is convolution of their digit sequences:
digits are polynomial coefficients, and multiplying polynomials
convolves coefficients (c_k = Σ_{i+j=k} a_i·b_j). The convolution
theorem says convolution becomes pointwise multiplication after a
Fourier transform, and the FFT computes that transform in
O(n log n). So the algorithm is: transform both digit sequences,
multiply pointwise, inverse-transform, round to integers, propagate
carries. The subtlety is the rounding — float64 FFT output is only
approximately integral — so the code bounds the largest possible
convolution coefficient and keeps it far below the float64 exactness
ceiling (details in `LEARN.md` §4).

## Benchmark results

End-to-end wall time (best of up to 5 runs; includes digit
conversion). Operands are seeded random ints with the stated number
of decimal digits. "—" means the method exceeded the 20 s time
budget at a smaller size and was skipped. Measured on a shared-CPU
Linux VM (Python 3.12, NumPy 1.26) — treat absolute times as
approximate, growth rates as the signal.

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

Reading the table:

- **FFT vs the other Python implementations:** FFT wins at every
  size, because NumPy's transform runs in compiled code while the
  naive and Karatsuba loops are interpreted Python. The asymptotic
  gap still shows in the growth rates: from 1,000 → 30,000 digits
  (30× larger inputs), naive grows ~1,320×, Karatsuba ~360×, FFT
  ~30× — the ordering and rough exponents (2, 1.585, ~1) match
  theory, with fixed overheads at small sizes shifting exact ratios.
- **FFT vs built-in:** CPython's `*` is Karatsuba in C on base-2^30
  digits, so it wins until the FFT's asymptotics overcome the
  constant-factor disadvantage. Crossover lands between 100,000
  digits (built-in 25.6 ms vs FFT 29.5 ms) and 300,000 digits
  (FFT 86.1 ms vs built-in 163.5 ms).
- **The profiling lesson:** the first version of this FFT path
  converted ints to base-1000 digits by repeated `divmod` and took
  6,800 ms at 100,000 digits. The stage profile below shows why —
  conversion cost ~5,000 ms against 25 ms for the FFT itself.
  Switching to base-256 digits via `int.to_bytes`/`int.from_bytes`
  (C-speed, linear) cut end-to-end time to 29.5 ms.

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

## Complexity comparison

| Method | Complexity | Where the cost is |
|---|---|---|
| Naive (schoolbook) | O(n²) | Every pair of digits multiplied once |
| Karatsuba | O(n^log₂3) ≈ O(n^1.585) | 3 half-size products instead of 4, recursively |
| FFT | O(n log n) | Two forward transforms + one inverse, each O(N log N), N ≈ 2n after padding |
| Python built-in `*` | O(n^1.585), in C | Karatsuba on base-2^30 digits; wins on constants until ~10^5 digits |

n = number of digits (in the chosen base). Carry propagation adds
O(n) to every method.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python multiply.py     # smoke demo: all three methods vs built-in
pytest -q              # 111 tests, ground truth = Python's built-in *
python benchmark.py    # regenerates results/ (CSV, table, plot)
```

```python
from multiply import multiply, fft_multiply

multiply(123456789, 987654321, method="fft")   # 121932631112635269
fft_multiply(10**5000 - 1, 10**5000 - 1)       # exact, verified in tests
```

## Repo layout

- `multiply.py` — the three algorithms, digit-list plumbing, and the
  FFT exactness guard (adaptive base with a coefficient bound).
- `benchmark.py` — timing harness; asserts correctness at every size
  before timing, writes `results/`.
- `tests/test_multiply.py` — 111 deterministic tests: edge cases
  (zero, ±1, all-9s carry chains, powers of ten), seeded random
  inputs up to 100k digits, FFT-vs-naive convolution checks, and
  base-fallback tests.
- `results/` — benchmark CSV, markdown table, and plot.
- `LEARN.md` — study walkthrough: the math, the code map, and
  interview questions with model answers.

## Honest limitations

- This is an educational implementation. For production, use the
  built-in or GMP (which uses FFT-based multiplication via
  number-theoretic transforms at large sizes, avoiding float
  rounding entirely).
- The float64 FFT path is exact only while convolution coefficients
  stay under the enforced 2^50 bound; the code falls back to smaller
  bases and ultimately raises rather than return a wrong answer.
- Timings are from a shared-CPU VM; re-run `benchmark.py` for
  numbers on your hardware.
