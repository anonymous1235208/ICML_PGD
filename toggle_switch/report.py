"""Reconstruct the warm-start table from trial scores. Requires only NumPy."""
import argparse
from pathlib import Path

import numpy as np

ARCHIVE = Path(__file__).with_name("results.npz")
METHODS = {"pgd20": ("PGD", 20), "gd20": ("GD", 20), "gd200": ("GD", 200)}
HORIZONS = (15, 50)
N_SEEDS = 140
B = 199


def pvalues(observed, draws):
    """Upper-tail Monte Carlo p-values with ties counted against rejection."""
    observed, draws = np.asarray(observed), np.asarray(draws)
    if draws.shape != observed.shape + (B,):
        raise ValueError(f"Expected {B} bootstrap scores per observation")
    if not (np.isfinite(observed).all() and np.isfinite(draws).all()):
        raise ValueError("Nonfinite test statistic")
    return (1 + (draws >= observed[..., None]).sum(axis=-1)) / (B + 1)


def load_results(source):
    if source.is_file():
        with np.load(source, allow_pickle=False) as f:
            return dict(f)
    files = sorted(source.glob("*/T*_*.npz"))
    if not files:
        raise ValueError(f"No trial files in {source}")
    rows = []
    for path in files:
        with np.load(path, allow_pickle=False) as f:
            rows.append(dict(f))
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def summarize(data):
    expected = {(m, h, i) for m in METHODS for h in HORIZONS for i in range(N_SEEDS)}
    ids = list(zip(data["method"], data["horizon"], data["seed"]))
    if len(ids) != len(expected) or set(ids) != expected:
        raise ValueError("Expected each method, horizon and seed exactly once")
    if data["wins"].shape != (len(ids), B) or data["wins"].dtype != bool:
        raise ValueError("Invalid warm-start selection mask")
    if not np.isfinite(data["seconds"]).all() or (data["seconds"] <= 0).any():
        raise ValueError("Invalid trial duration")
    inputs = {}
    for (_, h, i), digest, key in zip(ids, data["data_hash"], data["key"], strict=True):
        if inputs.setdefault((h, i), (digest, tuple(key))) != (digest, tuple(key)):
            raise ValueError("Methods must use matching observations and keys")
    scores = np.where(data["wins"], data["warm"], data["random"])
    reject = pvalues(data["observed"], scores) <= 0.05
    result = {}
    for method in METHODS:
        mask = data["method"] == method
        counts = [int(reject[mask & (data["horizon"] == h)].sum()) for h in HORIZONS]
        times = data["seconds"][mask]
        result[method] = (*counts, float(np.median(times)), float(times.sum()))
    return result


def table(results):
    rows = ["| Method | Type I error | Power | Median time per trial | Total time |",
            "|---|---:|---:|---:|---:|"]
    for method, (name, starts) in METHODS.items():
        null, alt, median, seconds = results[method]
        hours, minutes = divmod(round(seconds / 60), 60)
        duration = f"{hours} h {minutes:02d} min" if hours else f"{minutes} min"
        rates = ["100%" if n == N_SEEDS else f"{n/N_SEEDS:.2%}" for n in (null, alt)]
        rows.append(f"| {name} — {starts} starts + warm | {rates[0]} | {rates[1]} | "
                    f"{median:.2f} s | {duration} |")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=ARCHIVE,
                        help="Compact .npz archive or directory of completed runs")
    print(table(summarize(load_results(parser.parse_args().source))))
