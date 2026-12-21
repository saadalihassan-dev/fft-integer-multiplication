# LEARN.md — understanding this project well enough to defend it

This file is a study guide for the code in this repo. Read it alongside
`multiply.py`. By the end you should be able to explain, without notes:
why FFT multiplication works, where the floating-point danger is and how
the code avoids it, and how the three algorithms compare.

---

## 1. The one idea everything rests on

**Multiplying numbers is convolving their digits.**

Write a number as a polynomial evaluated at the base. In base 1000:

```
12345 = 345 + 12·1000        →  digits [345, 12]
```

Think of the digits as polynomial coefficients: A(x) = 345 + 12x. Then
A(1000) = 12345. If B(x) is another number's digit polynomial, the
product polynomial A(x)·B(x) has coefficients

```
c_k = Σ_{i+j=k} a_i · b_j
```

That sum is the **convolution** of the two digit sequences. Evaluate
the product polynomial at x = base and you get the integer product —
except the coefficients c_k can be much larger than the base, so one
final pass (**carry propagation**) pushes overflow upward: a coefficient
of 2500 in base 1000 becomes digit 500 plus a carry of 2.

So every multiplication algorithm is really a convolution algorithm
plus an O(n) carry pass. The three methods in this repo differ only in
how they convolve:

| Method | Convolution cost | Idea |
|---|---|---|
| Naive | O(n²) | Compute every c_k directly: n·m digit products |
| Karatsuba | O(n^1.585) | Split in half; 3 half-size products instead of 4 |
| FFT | O(n log n) | Convolution theorem: transform, multiply pointwise, transform back |

## 2. The convolution theorem, in plain terms

The DFT (discrete Fourier transform) re-expresses a sequence by "how
much of each frequency it contains." The convolution theorem says:

> Convolution in the time domain = pointwise multiplication in the
> frequency domain.

Why should that be true? Intuition: a pure frequency (a complex
exponential e^{iωt}) is an *eigenfunction* of convolution — convolving
anything with a pure tone just scales that tone, it doesn't change its
shape. So if you decompose both sequences into pure tones, convolution
acts independently on each tone, and "acts independently" means
pointwise multiplication of the tone amplitudes. The DFT is exactly
that decomposition, and the FFT computes it in O(n log n) instead of
O(n²) by recursively splitting even/odd indices (the Cooley–Tukey
trick — the same divide-and-conquer spirit as Karatsuba).

The pipeline in `convolve_fft`:

1. Zero-pad both digit lists to a common power-of-two length ≥
   len(a) + len(b) − 1. Padding matters: the DFT computes *circular*
   convolution (indices wrap around); padding with enough zeros makes
   the circular result equal the linear convolution we want.
2. `rfft` both sequences. `rfft` is the FFT for real-valued input —
   the spectrum of a real signal is conjugate-symmetric, so half the
   output is redundant and NumPy skips computing it.
3. Multiply the spectra pointwise.
4. `irfft` back to the time domain.
5. Round to the nearest integer (see §4 for why this is safe here).
6. Carry-propagate in the chosen base.

## 3. Karatsuba in one paragraph

Split each operand at m digits: a = a₀ + a₁B^m, b = b₀ + b₁B^m.
Schoolbook needs four products (a₀b₀, a₀b₁, a₁b₀, a₁b₁). Karatsuba
observes that the two cross terms come for free from one extra
product: (a₀+a₁)(b₀+b₁) − a₀b₀ − a₁b₁ = a₀b₁ + a₁b₀. So three
half-size multiplications instead of four. The recurrence
T(n) = 3T(n/2) + O(n) solves to O(n^log₂3) ≈ O(n^1.585). The code
switches to naive convolution below 32 digits, where recursion
overhead stops paying.

## 4. Where rounding bites (the floating-point story)

The FFT computes in float64. The inverse transform returns values like
2499.9999998 instead of 2500, and we round. Rounding is exact **only
if** the true coefficient is close enough to an integer that float
error can't push it across a .5 boundary.

How big can a coefficient get? c_k is a sum of at most
min(len(a), len(b)) products of digits, each ≤ (base−1)²:

```
max coefficient ≤ min(len(a), len(b)) · (base − 1)²
```

float64 represents integers exactly up to 2^53 ≈ 9×10^15. FFT error
grows slowly (roughly like √log n ulps), so this code keeps the bound
under **2^50** — a few bits of headroom. The FFT path uses **base
256** — the int's own bytes via `int.to_bytes` — for a reason that has
nothing to do with rounding: converting with repeated `divmod` by
1000 is O(n²) in word operations, and the stage profile in the README
shows it costing ~5,000 ms at 100,000 digits against ~25 ms for the
FFT itself. Byte conversion costs ~0.2 ms. Base 256 also satisfies
the coefficient bound easily: a 100,000-digit input is ~41,500 bytes,
so the bound is 41,500 · 255² ≈ 2.7×10^9 — six orders of magnitude
below the limit. If the bound were ever exceeded (around 10^10
digits), the code falls back to decimal bases 1000 → 100 → 10 chosen
by the same bound, and raises rather than return a possibly-wrong
answer if no base is safe. Production libraries (GMP) avoid
the issue entirely at huge sizes with number-theoretic transforms:
do the convolution modulo several primes of the form c·2^k + 1
(where exact roots of unity exist), then recombine with the Chinese
remainder theorem. Exact integer arithmetic, no rounding — at the
cost of more machinery.

## 5. Code map

- `int_to_digits` / `digits_to_int` — convert between Python ints and
  little-endian digit lists (`digits[0]` is least significant, which
  makes carries and shifts natural).
- `carry_propagate` — normalize digits into [0, base). O(n).
- `convolve_naive` — the O(n²) double loop. This *is* schoolbook
  multiplication before carries.
- `convolve_fft` — pad → rfft → pointwise multiply → irfft → round.
- `_coefficient_bound` / `_choose_fft_base` — the exactness guard.
- `_int_to_byte_digits` / `_fft_multiply_unsigned` — the base-256 fast
  path (`int.to_bytes` / `int.from_bytes`) with decimal-base fallback.
- `_karatsuba_digits` — recursive three-product split, with
  `_add_digits` / `_sub_digits` / `_shift` helpers.
- `multiply(a, b, method=...)` — public API; handles sign and zero,
  dispatches to the three algorithms.
- `tests/test_multiply.py` — ground truth is Python's built-in `*`;
  seeded random tests plus edge cases (0, ±1, all-9s carry chains,
  powers of ten, 100k-digit FFT check).
- `benchmark.py` — times all methods end-to-end, verifies every
  result, writes the CSV/table/plot in `results/`.

## 6. Interview questions, with model answers

**Q: Why does FFT multiplication work?**
Multiplication of numbers is convolution of digit sequences, because
digits are polynomial coefficients and polynomial multiplication
convolves coefficients. The convolution theorem turns convolution
into pointwise multiplication after a Fourier transform, and the FFT
computes that transform in O(n log n). So the whole multiplication is
transform–multiply–inverse-transform plus a linear carry pass.

**Q: What's the complexity, and where does each term come from?**
O(n log n) for the FFT path: two forward transforms and one inverse,
each O(N log N) with N ≈ 2n (padding to the next power of two at
least doubles the length, a constant factor), pointwise multiply
O(N), carry pass O(N). Naive is O(n²) — every pair of digits gets
multiplied. Karatsuba is O(n^log₂3) ≈ O(n^1.585) from the recurrence
T(n) = 3T(n/2) + O(n).

**Q: Where does floating-point rounding bite, and how do you handle it?**
The inverse FFT returns near-integers, not integers. Rounding is safe
only while true coefficients stay well below 2^53. I bound the
largest possible coefficient by min(len(a), len(b))·(base−1)² and
keep it under 2^50: base 256 satisfies that up to ~10^10 digits, and
decimal bases (1000 → 100 → 10) are the fallback if it ever doesn't.
Tests verify exactness against Python's built-in multiplication up
to 100k digits, including the all-9s worst case where every
coefficient is maximal.

**Q: Why base 256 instead of base 10 or base 1000?**
Two forces: coefficient size (smaller base = smaller coefficients =
safer rounding) and conversion cost. Base 1000 looks attractive —
each digit is three decimal digits — but converting a Python int to
base-1000 digits by repeated `divmod` is O(n²) in word operations,
and profiling showed conversion costing ~200× the FFT itself at
100,000 digits. Base 256 sidesteps conversion entirely:
`int.to_bytes` and `int.from_bytes` convert in C in linear time.
Coefficients stay small (≤ ~2.7×10^9 at 100k digits), and the FFT is
only slightly larger than base 1000's. The decimal bases remain as a
fallback if the exactness bound is ever exceeded. Lesson: profile
before optimizing — the bottleneck was not where the algorithm
textbook points.

**Q: Why pad to a power of two? Why rfft instead of fft?**
The DFT computes circular convolution; padding to at least
len(a)+len(b)−1 zeros makes circular and linear convolution agree.
Powers of two are where the FFT's recursive splitting is cleanest
and fastest. `rfft` exploits conjugate symmetry of real inputs to
compute only half the spectrum — same result, roughly half the work.

**Q: Your benchmark shows Python's built-in `*` winning at most
sizes. Why build this?**
CPython multiplies in C with Karatsuba on base-2^30 digits — no
interpreter overhead, no float conversion — so it wins until the
FFT's asymptotics take over. In this repo's benchmark the crossover
lands between 100,000 digits (built-in 25.6 ms vs FFT 29.5 ms) and
300,000 digits (FFT 86 ms vs built-in 163 ms, ~1.9× faster). The
project's point is understanding the algorithms and the engineering
around them (exactness bounds, conversion costs, testing against an
independent ground truth). In production you'd use the built-in or
GMP; GMP itself switches to FFT-based multiplication (via NTTs)
above certain thresholds — the same idea at industrial scale, with
the crossover at larger sizes because its Karatsuba is also in C.

**Q: How did you test it?**
Against Python's built-in multiplication as an independent ground
truth: parametrized edge cases (zero, ±1, single digits, all-9s
carry chains, 10^k and 10^k ± 1, sign combinations), seeded random
inputs from 10 bits to 100k digits, uneven operand sizes, and a
direct FFT-vs-naive convolution comparison on random digit lists.
The benchmark also asserts correctness at every size it times, so
the performance numbers can't be bought with wrong answers.

**Q: What would break first at 10^7 digits?**
Not the rounding: base 256 at 10^7 digits is ~4.15M bytes, bound
≈ 2.7×10^11, still far under 2^50. The first real costs are the
Python-level carry loop (~8.3M iterations, a few hundred ms) and FFT
array memory (2^24 complex128 values ≈ 256 MB per spectrum — that
one actually bites). Fixes: vectorize carry propagation in NumPy
(repeated carry passes; coefficients < 256^5 means ~5 passes), and
chunk the convolution (split operands, convolve pieces) to bound
memory. Both are good "next step" answers; neither is needed at
benchmark scale.

**Q: Karatsuba vs FFT — when does each win?**
Karatsuba has small constants and exact integer arithmetic, so it
wins at moderate sizes. FFT's O(n log n) wins asymptotically, but
float conversion and transform overhead mean the crossover is at
thousands of digits, not tens. The benchmark plot shows the actual
crossover on this machine; on log-log axes you can read the
exponents off the slopes (≈2, ≈1.585, ≈1).

## 7. Things to try yourself

1. Change `_KARATSUBA_THRESHOLD` and re-run the benchmark. Where's
   the sweet spot, and why?
2. Replace `rfft`/`irfft` with `fft`/`ifft` (taking `.real` at the
   end). How much slower is it?
3. Break the rounding on purpose: force the FFT path to use a huge
   base (e.g. chunk digits into base 10^6 groups) and find an input
   size where results go wrong. Compare against the coefficient
   bound prediction.
4. Implement the three-modulus NTT version for one prime
   (e.g. 998244353 = 119·2^23 + 1) and verify it against
   `convolve_naive` on random inputs.
