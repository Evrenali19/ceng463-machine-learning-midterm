"""Q5(c): paired bootstrap of a Macro-F1 / accuracy difference on validation predictions (D-042).

Primary: paired GROUP bootstrap (unit = feature-vector group from the frozen manifest). Secondary: paired ROW
bootstrap. Both are conditional on the fixed trained models (training variability is not resampled).
Macro-F1 over labels [-1, 1] is computed from weighted confusion counts; weights = how often each row is drawn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.protocol.config import POSITIVE_LABEL

N_BOOT = 10_000
SEED_GROUP = 42
SEED_ROW = 43
CI_LEVEL = 0.95


def _f1(tp, fp, fn):
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)  # zero_division = 0 (as sklearn's default here)


def weighted_metrics(w: np.ndarray, y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Macro-F1 and accuracy for weight matrix w (n_boot x n_rows); y, p in {-1, 1}."""
    pos_t, pos_p = y == POSITIVE_LABEL, p == POSITIVE_LABEL
    tp = w @ (pos_t & pos_p)
    fn = w @ (pos_t & ~pos_p)
    fp = w @ (~pos_t & pos_p)
    tn = w @ (~pos_t & ~pos_p)
    macro = 0.5 * (_f1(tp, fp, fn) + _f1(tn, fn, fp))  # phishing class and legitimate class
    acc = (tp + tn) / w.sum(1)
    return macro, acc


def group_weights(group_codes: np.ndarray, rng: np.random.Generator, n_boot: int, chunk: int = 1000):
    """Yield (draws, row weights): draws = sampled group indices (n_chunk x G); weight of a row = draws of its group."""
    G = int(group_codes.max()) + 1
    for start in range(0, n_boot, chunk):
        n = min(chunk, n_boot - start)
        draws = rng.integers(0, G, size=(n, G))
        counts = np.zeros((n, G), dtype=np.int32)
        np.add.at(counts, (np.repeat(np.arange(n), G), draws.ravel()), 1)
        yield draws, counts[:, group_codes]


def row_weights(n_rows: int, rng: np.random.Generator, n_boot: int, chunk: int = 1000):
    for start in range(0, n_boot, chunk):
        n = min(chunk, n_boot - start)
        draws = rng.integers(0, n_rows, size=(n, n_rows))
        counts = np.zeros((n, n_rows), dtype=np.int32)
        np.add.at(counts, (np.repeat(np.arange(n), n_rows), draws.ravel()), 1)
        yield draws, counts


def paired_bootstrap(y, pred_a, pred_b, groups=None, n_boot: int = N_BOOT, seed: int = SEED_GROUP) -> pd.DataFrame:
    """One row per resample: Macro-F1 and accuracy of A and B and their differences (A - B)."""
    y, pa, pb = (np.asarray(v) for v in (y, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    if groups is not None:
        codes = pd.factorize(np.asarray(groups), sort=True)[0]
        gen = group_weights(codes, rng, n_boot)
    else:
        gen = row_weights(len(y), rng, n_boot)
    out = []
    for _, w in gen:
        wf = w.astype(np.float64)
        ma, aa = weighted_metrics(wf, y, pa)
        mb, ab = weighted_metrics(wf, y, pb)
        out.append(pd.DataFrame({"n_rows_in_resample": w.sum(1), "macro_f1_a": ma, "macro_f1_b": mb,
                                 "accuracy_a": aa, "accuracy_b": ab}))
    df = pd.concat(out, ignore_index=True)
    df.insert(0, "resample", np.arange(len(df)))
    df["macro_f1_diff"] = df.macro_f1_a - df.macro_f1_b
    df["accuracy_diff"] = df.accuracy_a - df.accuracy_b
    return df


def summarize(samples: pd.DataFrame, observed: dict, level: float = CI_LEVEL) -> dict:
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    out = {}
    for stat in ("macro_f1_diff", "accuracy_diff"):
        v = samples[stat].to_numpy()
        out[stat] = {"observed": observed[stat], "bootstrap_mean": float(v.mean()), "bootstrap_sd": float(v.std(ddof=1)),
                     f"percentile_{lo:g}": float(np.percentile(v, lo)), f"percentile_{hi:g}": float(np.percentile(v, hi))}
    out["n_rows_in_resample"] = {"min": int(samples.n_rows_in_resample.min()),
                                 "median": float(samples.n_rows_in_resample.median()),
                                 "max": int(samples.n_rows_in_resample.max())}
    return out
