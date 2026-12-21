"""Large integer multiplication: naive, Karatsuba, and FFT-based.

Why this exists
---------------
Multiplying two n-digit numbers the schoolbook way costs O(n^2) single-digit
multiplications. The FFT-based method here costs O(n log n). The bridge
between the two is one idea:

    Multiplication of numbers  ==  convolution of their digit sequences.

If A(x) = a0 + a1 x + a2 x^2 + ... and B(x) = b0 + b1 x + b2 x^2 + ... are
polynomials whose coefficients are the digits of two numbers (in some base),
then the product A(x) * B(x) has coefficients

    c_k = sum_{i + j = k} a_i * b_j,

which is exactly the convolution of the digit sequences. Evaluating the
product polynomial at x = base and carrying digits >= base back into range
gives the integer product.

The convolution theorem says convolution in the "time" domain is pointwise
multiplication in the frequency domain, and the FFT computes the frequency
representation in O(n log n). So: FFT both digit sequences, multiply
pointwise, inverse FFT, round to integers, propagate carries. Done.

Representation
--------------
Numbers are stored as little-endian digit lists in a chosen base:
digits[0] is the least significant digit. Example: 12345 in base 1000 is
[345, 12] because 345 + 12 * 1000 = 12345.

Base choice and FFT exactness
-----------------------------
The FFT works in float64, so the recovered convolution coefficients are
only *approximately* integers; we round them to the nearest integer. That
rounding is exact only while the true coefficients stay well below the
float64 exact-integer ceiling of 2^53. A convolution coefficient is a sum
of at most min(len(a), len(b)) products of digits, each at most
(base - 1)^2, so

    max coefficient <= min(len(a), len(b)) * (base - 1)^2.

We keep that bound under 2^50 (a conservative margin below 2^53). The FFT
path normally uses **base 256** — the int's own bytes, obtained with
``int.to_bytes`` — because converting via repeated ``divmod`` by 1000 is
O(n^2) in word operations and, as the benchmark's stage profile shows,
would otherwise dominate the entire computation at large sizes. Base 256
keeps the bound satisfied up to roughly 10^10 digits. If the bound were
ever exceeded, the code falls back to decimal bases (1000, then 100,
then 10) chosen by the same bound, and raises rather than return a
silently wrong answer if no base is safe. (Production libraries such as
GMP switch to number-theoretic transforms modulo several primes plus CRT
for the largest sizes, avoiding floating point entirely.)

All public functions take and return Python ints and handle signs and
zero. Python's built-in ``*`` is used only in tests/benchmarks as ground
truth, never inside the algorithms.
"""

from __future__ import annotations

import numpy as np

# Candidate bases for the FFT path, largest first. Larger base = fewer
# digits = smaller FFT, but larger convolution coefficients.
_FFT_BASES = (1000, 100, 10)

# Conservative ceiling for convolution coefficients. float64 represents
# integers exactly up to 2^53; FFT rounding error grows slowly with size,
# so staying under 2^50 leaves several bits of headroom and makes
# round-to-nearest exact for every input this project tests.
_COEFF_LIMIT = 2**50

# Karatsuba switches to naive convolution below this many digits, where
# the recursion overhead stops paying for itself.
_KARATSUBA_THRESHOLD = 32


# ---------------------------------------------------------------------------
# Digit-list plumbing
# ---------------------------------------------------------------------------

def int_to_digits(n: int, base: int) -> list[int]:
    """Convert a non-negative int to a little-endian digit list in ``base``.

    >>> int_to_digits(12345, 1000)
    [345, 12]
    >>> int_to_digits(0, 1000)
    [0]
    """
    if n < 0:
        raise ValueError("int_to_digits expects a non-negative integer")
    if n == 0:
        return [0]
    digits = []
    while n > 0:
        n, remainder = divmod(n, base)
        digits.append(remainder)
    return digits


def digits_to_int(digits: list[int], base: int) -> int:
    """Convert a little-endian digit list back to an int (Horner's method)."""
    value = 0
    for digit in reversed(digits):
        value = value * base + digit
    return value


def carry_propagate(digits: list[int], base: int) -> list[int]:
    """Normalize digits so every digit is in [0, base).

    Convolution produces "digits" that can be far larger than the base
    (e.g. a coefficient of 2500 in base 1000). This pass pushes each
    digit's overflow into the next position: 2500 -> digit 500, carry 2.
    Runs in O(n). Input digits must be non-negative.
    """
    result = []
    carry = 0
    for digit in digits:
        total = digit + carry
        result.append(total % base)
        carry = total // base
    while carry > 0:
        result.append(carry % base)
        carry //= base
    # Strip leading zeros, but keep a single zero for the number 0.
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _add_digits(a: list[int], b: list[int], base: int) -> list[int]:
    """Add two normalized digit lists, returning a normalized digit list."""
    length = max(len(a), len(b))
    summed = [
        (a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)
        for i in range(length)
    ]
    return carry_propagate(summed, base)


def _sub_digits(a: list[int], b: list[int], base: int) -> list[int]:
    """Subtract digit list ``b`` from ``a``. Requires value(a) >= value(b)."""
    result = []
    borrow = 0
    for i in range(len(a)):
        diff = a[i] - borrow - (b[i] if i < len(b) else 0)
        if diff < 0:
            diff += base
            borrow = 1
        else:
            borrow = 0
        result.append(diff)
    if borrow:
        raise ValueError("_sub_digits requires value(a) >= value(b)")
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return result


def _shift(digits: list[int], places: int) -> list[int]:
    """Multiply a digit list by base**places (prepend zero digits)."""
    if digits == [0]:
        return [0]
    return [0] * places + digits


# ---------------------------------------------------------------------------
# Convolution: the shared core of every method
# ---------------------------------------------------------------------------

def convolve_naive(a: list[int], b: list[int]) -> list[int]:
    """Direct O(len(a) * len(b)) convolution.

    c[k] = sum_{i+j=k} a[i] * b[j]. This double loop *is* schoolbook
    multiplication before carries are propagated.
    """
    if not a or not b:
        return [0]
    result = [0] * (len(a) + len(b) - 1)
    for i, a_digit in enumerate(a):
        if a_digit == 0:
            continue  # multiplying by a zero digit contributes nothing
        for j, b_digit in enumerate(b):
            result[i + j] += a_digit * b_digit
    return result


def _next_power_of_two(n: int) -> int:
    """Smallest power of two >= n (FFT lengths are fastest at powers of 2)."""
    size = 1
    while size < n:
        size *= 2
    return size


def convolve_fft(a: list[int], b: list[int]) -> list[int]:
    """Convolution via FFT: O(n log n) instead of O(n^2).

    Steps: zero-pad both sequences to a common power-of-two length (so the
    FFT's circular convolution equals the linear convolution we want),
    transform with the real FFT, multiply pointwise (the convolution
    theorem), inverse-transform, and round to the nearest integer.

    The caller is responsible for keeping coefficients below the exactness
    bound (see ``_choose_fft_base``); this function assumes rounding is safe.
    """
    if not a or not b:
        return [0]
    full_length = len(a) + len(b) - 1
    size = _next_power_of_two(full_length)

    # rfft is the FFT specialized for real-valued input: the spectrum of a
    # real signal is conjugate-symmetric, so rfft computes only half of it.
    spectrum_a = np.fft.rfft(np.asarray(a, dtype=np.float64), n=size)
    spectrum_b = np.fft.rfft(np.asarray(b, dtype=np.float64), n=size)
    convolution = np.fft.irfft(spectrum_a * spectrum_b, n=size)

    # True coefficients are non-negative integers; float error may leave
    # values like 2499.9999998 or -1e-12. Round, then clip tiny negatives.
    rounded = np.rint(convolution[:full_length])
    rounded = np.maximum(rounded, 0)
    return [int(value) for value in rounded]


def _coefficient_bound(len_a: int, len_b: int, base: int) -> int:
    """Upper bound on any convolution coefficient for the given sizes/base."""
    return min(len_a, len_b) * (base - 1) ** 2


def _choose_fft_base(a: int, b: int) -> tuple[int, list[int], list[int]]:
    """Pick the largest base whose FFT coefficients stay safely exact.

    Returns (base, digits_a, digits_b). Larger bases give shorter digit
    lists (faster FFTs) but bigger coefficients; we take the largest base
    whose coefficient bound stays under _COEFF_LIMIT.
    """
    for base in _FFT_BASES:
        digits_a = int_to_digits(a, base)
        digits_b = int_to_digits(b, base)
        if _coefficient_bound(len(digits_a), len(digits_b), base) < _COEFF_LIMIT:
            return base, digits_a, digits_b
    # Even base 10 overflowed: the inputs have on the order of 10^13
    # digits. Refuse rather than return a silently wrong answer.
    raise ValueError(
        "inputs too large for exact float64 FFT convolution; "
        "a number-theoretic transform would be required"
    )


def _int_to_byte_digits(n: int) -> list[int]:
    """Base-256 digits of a non-negative int, least significant first.

    ``int.to_bytes`` does this conversion in C. The naive alternative —
    repeated ``divmod`` by 1000 — is O(n^2) in word operations and, as
    the benchmark's stage profile shows, costs ~100x more than the FFT
    itself at 100,000 digits. Byte digits keep conversion negligible.
    """
    if n == 0:
        return [0]
    return list(n.to_bytes((n.bit_length() + 7) // 8, "little"))


def _fft_multiply_unsigned(a: int, b: int) -> int:
    """FFT multiplication of two non-negative ints.

    Fast path: base-256 byte digits (C-speed conversion both ways).
    The coefficient bound for base 256 stays under _COEFF_LIMIT up to
    roughly 10^10 digits; beyond that, fall back to the adaptive
    decimal-base path, which raises if no base is safe.
    """
    digits_a = _int_to_byte_digits(a)
    digits_b = _int_to_byte_digits(b)
    if _coefficient_bound(len(digits_a), len(digits_b), 256) < _COEFF_LIMIT:
        carried = carry_propagate(convolve_fft(digits_a, digits_b), 256)
        # carry_propagate guarantees every digit is in [0, 256), so the
        # list converts straight back to bytes.
        return int.from_bytes(bytes(carried), "little")
    base, digits_a, digits_b = _choose_fft_base(a, b)
    digits = convolve_fft(digits_a, digits_b)
    return digits_to_int(carry_propagate(digits, base), base)


# ---------------------------------------------------------------------------
# Karatsuba
# ---------------------------------------------------------------------------

def _karatsuba_digits(a: list[int], b: list[int], base: int) -> list[int]:
    """Karatsuba multiplication on normalized digit lists.

    Split each number at m digits: a = a0 + a1 * B^m, b = b0 + b1 * B^m.
    Schoolbook needs four half-size products; Karatsuba needs three:

        z0 = a0 * b0
        z2 = a1 * b1
        z1 = (a0 + a1) * (b0 + b1) - z0 - z2     (= a0*b1 + a1*b0)

    and the answer is z0 + z1 * B^m + z2 * B^(2m). Three recursive calls
    instead of four gives complexity O(n^log2(3)) ≈ O(n^1.585).
    """
    if min(len(a), len(b)) < _KARATSUBA_THRESHOLD:
        return carry_propagate(convolve_naive(a, b), base)

    m = max(len(a), len(b)) // 2
    a0, a1 = a[:m], a[m:]
    b0, b1 = b[:m], b[m:]

    z0 = _karatsuba_digits(a0, b0, base)
    z2 = _karatsuba_digits(a1, b1, base)
    middle = _karatsuba_digits(
        _add_digits(a0, a1, base), _add_digits(b0, b1, base), base
    )
    z1 = _sub_digits(_sub_digits(middle, z0, base), z2, base)

    result = _add_digits(z0, _shift(z1, m), base)
    result = _add_digits(result, _shift(z2, 2 * m), base)
    return result


# ---------------------------------------------------------------------------
# Public API: int in, int out
# ---------------------------------------------------------------------------

def _multiply_unsigned(a: int, b: int, method: str) -> int:
    """Multiply two non-negative ints with the chosen method."""
    if a == 0 or b == 0:
        return 0
    if method == "naive":
        base = 1000
        digits = convolve_naive(int_to_digits(a, base), int_to_digits(b, base))
        return digits_to_int(carry_propagate(digits, base), base)
    if method == "karatsuba":
        base = 1000
        digits = _karatsuba_digits(
            int_to_digits(a, base), int_to_digits(b, base), base
        )
        return digits_to_int(digits, base)
    if method == "fft":
        return _fft_multiply_unsigned(a, b)
    raise ValueError(f"unknown method: {method!r} (use 'naive', 'karatsuba', or 'fft')")


def multiply(a: int, b: int, method: str = "fft") -> int:
    """Multiply two integers with the chosen algorithm.

    ``method`` is one of "naive" (O(n^2) schoolbook), "karatsuba"
    (O(n^1.585)), or "fft" (O(n log n), the default). Signs are handled
    by multiplying absolute values and restoring the sign at the end.
    """
    if not isinstance(a, int) or not isinstance(b, int):
        raise TypeError("multiply expects Python ints")
    sign = -1 if (a < 0) != (b < 0) else 1
    return sign * _multiply_unsigned(abs(a), abs(b), method)


def naive_multiply(a: int, b: int) -> int:
    """Schoolbook O(n^2) multiplication."""
    return multiply(a, b, method="naive")


def karatsuba_multiply(a: int, b: int) -> int:
    """Karatsuba O(n^1.585) multiplication."""
    return multiply(a, b, method="karatsuba")


def fft_multiply(a: int, b: int) -> int:
    """FFT-based O(n log n) multiplication."""
    return multiply(a, b, method="fft")


if __name__ == "__main__":
    # Tiny smoke demo: multiply two 60-digit numbers every way and check
    # each answer against Python's built-in multiplication.
    x = 123456789012345678901234567890123456789012345678901234567890
    y = 987654321098765432109876543210987654321098765432109876543210
    expected = x * y
    for name in ("naive", "karatsuba", "fft"):
        result = multiply(x, y, method=name)
        status = "OK" if result == expected else "MISMATCH"
        print(f"{name:>9}: {status}  ({len(str(result))} digits)")
