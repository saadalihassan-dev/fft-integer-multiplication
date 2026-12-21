"""Tests for multiply.py.

Ground truth is Python's built-in big-integer multiplication (``a * b``),
which is implemented independently in C. Every test is deterministic:
random inputs come from a seeded generator, so failures reproduce exactly.

Run from the project root:  pytest -q
"""

import random

import pytest

import multiply as m

METHODS = ["naive", "karatsuba", "fft"]
SEED = 20261205


def random_int(rng: random.Random, bits: int) -> int:
    """A random positive int with exactly ``bits`` bits (top bit set)."""
    return rng.getrandbits(bits) | (1 << (bits - 1))


# ---------------------------------------------------------------------------
# Digit-list plumbing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("base", [10, 100, 1000])
@pytest.mark.parametrize(
    "value", [0, 1, 9, 10, 999, 1000, 12345, 10**30, 10**30 - 1]
)
def test_digit_round_trip(value, base):
    digits = m.int_to_digits(value, base)
    assert all(0 <= d < base for d in digits)
    assert m.digits_to_int(digits, base) == value


def test_int_to_digits_rejects_negative():
    with pytest.raises(ValueError):
        m.int_to_digits(-5, 1000)


def test_carry_propagate_normalizes():
    # 2500 in base 1000 -> digit 500, carry 2 into the next position.
    assert m.carry_propagate([2500], 1000) == [500, 2]
    # A long carry chain: 999 + 1 worth of overflow rippling upward.
    assert m.carry_propagate([1999, 999, 999], 1000) == [999, 0, 0, 1]
    # Zero stays zero; leading zeros are stripped.
    assert m.carry_propagate([0, 0, 0], 1000) == [0]
    assert m.carry_propagate([5, 0, 0], 1000) == [5]


# ---------------------------------------------------------------------------
# Convolution core
# ---------------------------------------------------------------------------

def test_convolution_matches_definition():
    # [1,2,3] * [4,5] by hand: c0=4, c1=5+8=13, c2=10+12=22, c3=15.
    assert m.convolve_naive([1, 2, 3], [4, 5]) == [4, 13, 22, 15]
    assert m.convolve_fft([1, 2, 3], [4, 5]) == [4, 13, 22, 15]


def test_fft_convolution_matches_naive_on_random_digits():
    rng = random.Random(SEED)
    for _ in range(50):
        a = [rng.randrange(1000) for _ in range(rng.randrange(1, 200))]
        b = [rng.randrange(1000) for _ in range(rng.randrange(1, 200))]
        assert m.convolve_fft(a, b) == m.convolve_naive(a, b)


def test_coefficient_bound_arithmetic():
    # min(10, 7) * 999^2 = 7 * 998001.
    assert m._coefficient_bound(10, 7, 1000) == 7 * 999**2
    # Base 1000 stays under the 2^50 limit for a million-digit input
    # (333,334 base-1000 digits): 333334 * 999^2 ≈ 3.3e11 << 2^50.
    assert m._coefficient_bound(333_334, 333_334, 1000) < m._COEFF_LIMIT


def test_choose_fft_base_prefers_1000():
    base, _, _ = m._choose_fft_base(10**5000, 10**5000)
    assert base == 1000


def test_choose_fft_base_falls_back_when_limit_is_tiny(monkeypatch):
    # Shrink the exactness limit so base 1000 and 100 both overflow;
    # the chooser must fall back to base 10 rather than risk bad rounding.
    monkeypatch.setattr(m, "_COEFF_LIMIT", 10**6)
    base, digits_a, digits_b = m._choose_fft_base(10**300, 10**300)
    assert base == 10
    assert m._coefficient_bound(len(digits_a), len(digits_b), base) < 10**6


def test_choose_fft_base_refuses_when_nothing_is_safe(monkeypatch):
    monkeypatch.setattr(m, "_COEFF_LIMIT", 10)
    with pytest.raises(ValueError):
        m._choose_fft_base(10**300, 10**300)


# ---------------------------------------------------------------------------
# Full multiplication vs built-in ground truth
# ---------------------------------------------------------------------------

EDGE_CASES = [
    (0, 0),
    (0, 12345),
    (1, 1),
    (1, -1),
    (-1, -1),
    (7, 6),
    (9, 9),
    (10, 10),
    (99, 99),
    (999, 999),                # carry chain in miniature
    (10**50 - 1, 10**50 - 1),  # fifty 9s squared: maximal carries
    (10**50, 10**50),          # pure powers of ten
    (10**50 + 1, 10**50 - 1),  # (x+1)(x-1) = x^2 - 1
    (-123456789, 987654321),
    (123456789, -987654321),
    (-987654321, -123456789),
]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("a,b", EDGE_CASES)
def test_edge_cases(method, a, b):
    assert m.multiply(a, b, method=method) == a * b


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bits", [10, 100, 1_000, 10_000])
def test_random_inputs(method, bits):
    rng = random.Random(SEED + bits)
    for _ in range(5):
        a = random_int(rng, bits)
        b = random_int(rng, bits)
        assert m.multiply(a, b, method=method) == a * b


@pytest.mark.parametrize("method", METHODS)
def test_uneven_sizes(method):
    # One operand much larger than the other (stresses Karatsuba splits
    # and FFT padding with very different lengths).
    rng = random.Random(SEED)
    a = random_int(rng, 50_000)
    b = random_int(rng, 37)
    assert m.multiply(a, b, method=method) == a * b


def test_fft_at_100k_digits():
    # ~332,000 bits ≈ 100,000 decimal digits. Exercises the FFT path at
    # benchmark scale and confirms rounding stays exact there.
    rng = random.Random(SEED)
    a = random_int(rng, 332_000)
    b = random_int(rng, 332_000)
    assert m.fft_multiply(a, b) == a * b


def test_all_nines_at_scale():
    # (10^k - 1)^2 = 999...800...01: the worst case for carry propagation
    # and for convolution coefficient size (every digit is maximal).
    a = 10**5000 - 1
    for method in METHODS:
        assert m.multiply(a, a, method=method) == a * a


def test_convenience_wrappers():
    a, b = 123456789123456789, 987654321987654321
    assert m.naive_multiply(a, b) == a * b
    assert m.karatsuba_multiply(a, b) == a * b
    assert m.fft_multiply(a, b) == a * b


def test_multiply_rejects_bad_input():
    with pytest.raises(TypeError):
        m.multiply(3.5, 2)
    with pytest.raises(ValueError):
        m.multiply(3, 2, method="magic")


# ---------------------------------------------------------------------------
# FFT byte-digit fast path and its fallback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [0, 1, 255, 256, 65535, 2**64, 10**100])
def test_byte_digits_round_trip(value):
    digits = m._int_to_byte_digits(value)
    assert all(0 <= d < 256 for d in digits)
    assert int.from_bytes(bytes(digits), "little") == value


def test_fft_falls_back_to_decimal_base(monkeypatch):
    # With the exactness limit at 100,000: for 10^300 the base-256 bound
    # (~8.1e6), base-1000 bound (~1.0e8), and base-100 bound (~1.5e6) all
    # overflow, but base 10 (~2.4e4) is safe — the FFT path must fall
    # back to base 10 and still produce the exact product.
    monkeypatch.setattr(m, "_COEFF_LIMIT", 100_000)
    a = 10**300
    assert m.fft_multiply(a, a) == a * a


def test_fft_refuses_when_nothing_is_safe(monkeypatch):
    monkeypatch.setattr(m, "_COEFF_LIMIT", 10)
    with pytest.raises(ValueError):
        m.fft_multiply(10**300, 10**300)
