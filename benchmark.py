"""Benchmark: naive vs Karatsuba vs FFT vs Python's built-in multiplication.

For each input size (in decimal digits) this script:
  1. generates two seeded random operands,
  2. times each method (best of a few runs; fewer runs at large sizes),
  3. verifies every result against Python's built-in ``a * b``,
  4. writes results/benchmark.csv, results/benchmark_table.md, and
     results/benchmark.png (log-log timing plot).

Timings are end-to-end: they include converting Python ints to digit
lists and back, because that is the cost a caller actually pays.

Slow methods are skipped at large sizes once a single run exceeds the
time budget — the table marks those cells with an em dash rather than
letting the benchmark run for minutes.

Run from the project root:  python benchmark.py
"""

from __future__ import annotations

import csv
import math
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNG files without a display
import matplotlib.pyplot as plt

import multiply as m

# Python caps int<->str conversion at 4300 digits by default; our largest
# operands have 100,000 digits, so raise the cap for digit counting.
sys.set_int_max_str_digits(1_000_000)

SEED = 20261205
SIZES_DIGITS = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000]
TIME_BUDGET_SECONDS = 20.0  # skip larger sizes for a method past this

METHODS = {
    "naive": m.naive_multiply,
    "karatsuba": m.karatsuba_multiply,
    "fft": m.fft_multiply,
    "builtin": lambda a, b: a * b,  # CPython's C implementation, for reference
}

RESULTS_DIR = Path(__file__).parent / "results"


def random_operand(rng: random.Random, digits: int) -> int:
    """Random int with exactly ``digits`` decimal digits."""
    bits = math.ceil(digits * math.log2(10))
    value = rng.getrandbits(bits) | (1 << (bits - 1))
    # getrandbits can overshoot the digit count by a hair; trim by
    # regenerating the leading digit range instead of looping rarely.
    while len(str(value)) > digits:
        value //= 10
    while len(str(value)) < digits:
        value = value * 10 + rng.randrange(10)
    return value


def time_method(func, a: int, b: int) -> float:
    """Best wall time in seconds, with repetitions adapted to speed.

    Fast calls are repeated up to 5 times (taking the minimum) so a
    single scheduling hiccup on a shared CPU can't dominate the table;
    slow calls run once.
    """
    best = math.inf
    for _ in range(5):
        start = time.perf_counter()
        func(a, b)
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
        if elapsed > 2.0:
            break
    return best


def run_benchmark() -> dict[str, dict[int, float | None]]:
    rng = random.Random(SEED)
    timings: dict[str, dict[int, float | None]] = {name: {} for name in METHODS}
    exhausted: set[str] = set()  # methods that blew the time budget

    for digits in SIZES_DIGITS:
        a = random_operand(rng, digits)
        b = random_operand(rng, digits)
        expected = a * b
        for name, func in METHODS.items():
            if name in exhausted:
                timings[name][digits] = None
                continue
            result = func(a, b)
            assert result == expected, f"{name} wrong at {digits} digits"
            elapsed = time_method(func, a, b)
            timings[name][digits] = elapsed
            print(f"{digits:>7,} digits  {name:>9}: {elapsed * 1000:10.3f} ms")
            if elapsed > TIME_BUDGET_SECONDS:
                exhausted.add(name)
                print(f"          ({name} exceeded time budget; larger sizes skipped)")
    return timings


def format_ms(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    return f"{seconds * 1000:,.3f}"


def write_outputs(timings: dict[str, dict[int, float | None]]) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    # CSV: raw seconds, empty cell where a method was skipped.
    with open(RESULTS_DIR / "benchmark.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["digits", *METHODS])
        for digits in SIZES_DIGITS:
            writer.writerow(
                [digits]
                + [
                    "" if timings[name][digits] is None else f"{timings[name][digits]:.6f}"
                    for name in METHODS
                ]
            )

    # Markdown table (milliseconds), pasted into the README verbatim.
    lines = [
        "| Digits | Naive (ms) | Karatsuba (ms) | FFT (ms) | Built-in `*` (ms) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for digits in SIZES_DIGITS:
        cells = [format_ms(timings[name][digits]) for name in METHODS]
        lines.append(f"| {digits:,} | " + " | ".join(cells) + " |")
    (RESULTS_DIR / "benchmark_table.md").write_text("\n".join(lines) + "\n")

    # Log-log plot: on log-log axes, polynomial growth shows up as a
    # straight line whose slope is the exponent — naive should slope ~2,
    # Karatsuba ~1.585, FFT ~1 (with a log factor).
    plt.figure(figsize=(8, 5.5))
    styles = {
        "naive": ("o-", "Naive O(n²)"),
        "karatsuba": ("s-", "Karatsuba O(n^1.585)"),
        "fft": ("^-", "FFT O(n log n)"),
        "builtin": ("x--", "Python built-in * (C, reference)"),
    }
    for name, (style, label) in styles.items():
        xs = [d for d in SIZES_DIGITS if timings[name][d] is not None]
        ys = [timings[name][d] * 1000 for d in xs]
        plt.plot(xs, ys, style, label=label)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Input size (decimal digits, per operand)")
    plt.ylabel("Time (ms, log scale)")
    plt.title("Large integer multiplication: algorithm comparison")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "benchmark.png", dpi=150)
    plt.close()


def report_crossovers(timings: dict[str, dict[int, float | None]]) -> None:
    """Print where FFT first beats each competitor, and the top-size gap."""
    print("\nCrossovers (first size where FFT is faster):")
    for rival in ("naive", "karatsuba", "builtin"):
        crossover = None
        for digits in SIZES_DIGITS:
            fft_t, rival_t = timings["fft"][digits], timings[rival][digits]
            if fft_t is not None and rival_t is not None and fft_t < rival_t:
                crossover = digits
                break
        print(f"  FFT vs {rival:>9}: {crossover:,} digits" if crossover else
              f"  FFT vs {rival:>9}: not within benchmarked sizes")

    largest = SIZES_DIGITS[-1]
    fft_t = timings["fft"][largest]
    builtin_t = timings["builtin"][largest]
    if fft_t and builtin_t:
        if fft_t < builtin_t:
            verdict = f"FFT is {builtin_t / fft_t:.1f}x faster"
        else:
            verdict = f"built-in is {fft_t / builtin_t:.1f}x faster"
        print(f"\nAt {largest:,} digits: FFT {fft_t * 1000:.3f} ms vs "
              f"built-in {builtin_t * 1000:.3f} ms ({verdict})")


def profile_fft_stages(digits: int = 100_000) -> str:
    """Time each stage of the FFT path separately at one large size.

    This is the measurement that motivated the base-256 byte-digit
    design: with decimal-base conversion (repeated divmod), conversion
    costs ~100x the FFT itself; with int.to_bytes it is negligible.
    Returns a markdown table.
    """
    rng = random.Random(SEED)
    a = random_operand(rng, digits)
    b = random_operand(rng, digits)

    def timed(label, func, *args):
        start = time.perf_counter()
        result = func(*args)
        return label, time.perf_counter() - start, result

    rows = []
    _, t, da = timed("int_to_digits base 1000 (divmod)", m.int_to_digits, a, 1000)
    rows.append(("Convert int → base-1000 digits (divmod loop)", t))
    _, t, db = timed("int_to_digits base 1000 (divmod)", m.int_to_digits, b, 1000)
    rows.append(("Convert second operand (same)", t))
    _, t, ba = timed("byte digits", m._int_to_byte_digits, a)
    rows.append(("Convert int → base-256 digits (int.to_bytes)", t))
    _, t, bb = timed("byte digits", m._int_to_byte_digits, b)
    rows.append(("Convert second operand (same)", t))
    _, t, conv = timed("convolve_fft", m.convolve_fft, ba, bb)
    rows.append(("FFT convolution (base 256)", t))
    _, t, carried = timed("carry", m.carry_propagate, conv, 256)
    rows.append(("Carry propagation", t))
    _, t, value = timed("from_bytes", int.from_bytes, bytes(carried), "little")
    rows.append(("Convert back (int.from_bytes)", t))
    assert value == a * b
    _, t, _ = timed("digits_to_int base 1000", m.digits_to_int,
                    m.carry_propagate(m.convolve_fft(da, db), 1000), 1000)
    rows.append(("Convert back via base-1000 Horner (for contrast)", t))

    print(f"\nFFT stage profile at {digits:,} digits:")
    for label, elapsed in rows:
        print(f"  {label:<52} {elapsed * 1000:9.3f} ms")

    lines = [
        f"FFT stage profile at {digits:,} digits (one run):",
        "",
        "| Stage | Time (ms) |",
        "|---|---:|",
    ]
    lines += [f"| {label} | {elapsed * 1000:,.3f} |" for label, elapsed in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    results = run_benchmark()
    write_outputs(results)
    report_crossovers(results)
    stage_table = profile_fft_stages()
    with open(RESULTS_DIR / "benchmark_table.md", "a") as f:
        f.write("\n" + stage_table + "\n")
    print(f"\nWrote {RESULTS_DIR}/benchmark.csv, benchmark_table.md, benchmark.png")
