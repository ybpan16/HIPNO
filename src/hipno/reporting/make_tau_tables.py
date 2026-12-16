"""Generate manuscript Tables 11 and 12 from the frozen seed-42 window exports."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


BOOTSTRAP_SEED = 20260741
REPLICATES = 5000
PATIENT_DRAWS = 100
SENSITIVITY_REPLICATES = 2000
CHECKPOINT = "run_seed_42_v9_A_nibp_fold_00_rerun_seed0_best.pt"
RANGES = [
    ("All", 0, np.inf),
    ("tau >= 0.32", 0.32, np.inf),
    ("0.32 <= tau <= 2.20", 0.32, 2.20),
    ("0.35 <= tau <= 2.20", 0.35, 2.20),
    ("0.40 <= tau <= 1.50", 0.40, 1.50),
]
AGREEMENT_METRICS = ("mae", "rmse", "bias", "pearson_r", "spearman_rho")
METRICS = ("mean_prediction", "mean_reference", *AGREEMENT_METRICS)
KEY = ["subject_id", "record_id", "start", "end"]


def load_windows(path, split):
    measurements = ["tau_pred", "tau_obs", "log_tau_pred", "tau_obs_log"]
    provenance = ["split", "checkpoint", "checkpoint_state", "abp_endpoint"]
    columns = KEY + measurements + provenance + ["tau_valid_eval"]
    frame = pd.read_csv(path, usecols=columns, dtype={"subject_id": "int64"})
    expected = {"split": split, "checkpoint_state": "ema", "abp_endpoint": "blend"}
    for col, value in expected.items():
        if not frame[col].eq(value).all():
            raise ValueError(f"{path}: expected {col}={value}")
    if not frame.checkpoint.str.rsplit("/", n=1).str[-1].eq(CHECKPOINT).all():
        raise ValueError(f"{path}: expected the frozen full seed-42 checkpoint")
    flags = frame.tau_valid_eval.astype(str).str.lower().map(
        {"true": True, "false": False, "1": True, "0": False})
    if flags.isna().any():
        raise ValueError(f"{path}: unrecognized tau_valid_eval")
    usable = frame.loc[flags, KEY + measurements]
    if usable.empty or usable[KEY].isna().any().any() or usable.duplicated(KEY).any():
        raise ValueError(f"{path}: empty cohort or invalid window keys")
    if (not np.isfinite(usable[measurements]).all().all()
            or (usable[["tau_pred", "tau_obs"]] <= 0).any().any()):
        raise ValueError(f"{path}: flagged windows require finite pairs and positive seconds")
    return usable


def patient_draws(n_patients, replicates=REPLICATES):
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    for start in range(0, replicates, 100):
        yield rng.integers(n_patients, size=(min(100, replicates - start), n_patients))


def correlation(x, y):
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    return (xc * yc).sum(axis=1) / np.sqrt((xc * xc).sum(axis=1) * (yc * yc).sum(axis=1))


def patient_agreement_metrics(x, y):
    difference = x - y
    return np.column_stack((
        np.abs(difference).mean(axis=1),
        np.sqrt((difference ** 2).mean(axis=1)),
        difference.mean(axis=1),
        correlation(x, y),
        correlation(rankdata(x, axis=1), rankdata(y, axis=1)),
    ))


def patient_metrics(x, y, log_baseline):
    values = [x.mean(axis=1), y.mean(axis=1), patient_agreement_metrics(x, y)]
    if log_baseline is not None:
        values.append(np.abs(log_baseline - y).mean(axis=1))
    return np.column_stack(values)


def summarize(point, replicates, names):
    if not np.isfinite(point).all() or not np.isfinite(replicates).all():
        raise ValueError("A reported statistic was undefined on this cohort or a bootstrap draw")
    low, high = np.quantile(replicates, [0.025, 0.975], axis=0, method="linear")
    return dict(zip(names, zip(point, low, high)))


def patient_summary(frame, scale, log_baseline=None, replicates=REPLICATES):
    means = frame.groupby("subject_id", sort=True)[["tau_pred", "tau_obs"]].mean().to_numpy()
    if scale == "ln_seconds":
        means = np.log(means)
    x, y = means.T
    point = patient_metrics(x[None, :], y[None, :], log_baseline)[0]
    samples = [patient_metrics(x[idx], y[idx], log_baseline) for idx in patient_draws(len(x), replicates)]
    names = METRICS if log_baseline is None else (*METRICS, "baseline_log_mae")
    return summarize(point, np.vstack(samples), names)


def weighted_ranks(value_codes, observation_weights):
    counts = np.bincount(value_codes, weights=observation_weights)
    midranks = np.cumsum(counts) - (counts - 1) / 2
    return midranks[value_codes]


def window_summary(frame, scale):
    # Resample whole patients. Patient multiplicities are carried to every window.
    x, y = frame[["tau_pred", "tau_obs"]].to_numpy().T
    if scale == "ln_seconds":
        x, y = np.log(x), np.log(y)
    ids, codes = np.unique(frame.subject_id, return_inverse=True)
    xcode = np.unique(x, return_inverse=True)[1]
    ycode = np.unique(y, return_inverse=True)[1]
    diff = x - y
    components = (np.ones(len(x)), x, y, np.abs(diff), diff * diff, diff, x*x, y*y, x*y)
    totals = np.column_stack([np.bincount(codes, weights=v) for v in components])

    def measure(patient_weights):
        n, sx, sy, sae, sse, signed, sxx, syy, sxy = patient_weights @ totals
        r = (sxy - sx*sy/n) / np.sqrt((sxx - sx*sx/n) * (syy - sy*sy/n))
        weights = patient_weights[codes]
        center = (n + 1) / 2
        rx = weighted_ranks(xcode, weights) - center
        ry = weighted_ranks(ycode, weights) - center
        rho = (weights*rx*ry).sum() / np.sqrt((weights*rx*rx).sum() * (weights*ry*ry).sum())
        return [sx/n, sy/n, sae/n, np.sqrt(sse/n), signed/n, r, rho]

    point = measure(np.ones(len(ids)))
    samples = [measure(np.bincount(idx, minlength=len(ids)))
               for batch in patient_draws(len(ids)) for idx in batch]
    return summarize(point, samples, METRICS)


def table12_rows(panel, split, level, scale, cohort, estimates, metrics,
                 cohort_name="full", replicates=REPLICATES, draws=None):
    for metric in metrics:
        estimate, low, high = estimates[metric]
        yield {"panel": panel, "split": split, "level": level, "scale": scale,
               "n_windows": len(cohort), "n_patients": cohort.subject_id.nunique(),
               "metric": metric, "estimate": estimate, "ci_low": low, "ci_high": high,
               "cohort": cohort_name, "bootstrap_replicates": replicates,
               "patient_draws_per_replicate": cohort.subject_id.nunique() if draws is None else draws,
               "estimate_type": "observed" if draws is None else "resample_median",
               "interval_type": "patient_bootstrap_ci" if draws is None else "resampling_percentile_range"}


def hundred_draw_summary(test):
    """Each row of indices is a fresh sample from all eligible test patients."""
    means = test.groupby("subject_id", sort=True)[["tau_pred", "tau_obs"]].mean().to_numpy()
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    indices = rng.choice(len(means), size=(SENSITIVITY_REPLICATES, PATIENT_DRAWS), replace=True)
    for scale in ("seconds", "ln_seconds"):
        pairs = means if scale == "seconds" else np.log(means)
        x = pairs[:, 0][indices]
        y = pairs[:, 1][indices]
        samples = patient_agreement_metrics(x, y)
        yield scale, summarize(np.median(samples, axis=0), samples, AGREEMENT_METRICS)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("training", "validation", "test"):
        parser.add_argument("--" + split, required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    train, val, test = (load_windows(getattr(args, s), s) for s in ("training", "validation", "test"))
    cohorts = [set(df.subject_id) for df in (train, val, test)]
    if any(cohorts[a] & cohorts[b] for a, b in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("Eligible patients overlap between splits")
    # Preserve the original fitted training-median predictor across all test ranges.
    log_baseline = train.groupby("subject_id").tau_obs_log.mean().median()
    t11, t12 = [], []
    test_patient_log = patient_summary(test, "ln_seconds", log_baseline)
    for label, lower, upper in RANGES:
        cohort = test[test.tau_obs.between(lower, upper)]
        estimates = (test_patient_log if label == "All"
                     else patient_summary(cohort, "ln_seconds", log_baseline))
        row = {"reference_range_s": label, "n_windows": len(cohort),
               "n_patients": cohort.subject_id.nunique()}
        for column, metric in [("baseline_log_mae", "baseline_log_mae"),
                               ("hipno_log_mae", "mae"), ("pearson_r", "pearson_r"),
                               ("spearman_rho", "spearman_rho")]:
            row[column], row[column+"_ci_low"], row[column+"_ci_high"] = estimates[metric]
        t11.append(row)

    for split, cohort in [("validation", val), ("test", test)]:
        raw = patient_summary(cohort, "seconds")
        logged = test_patient_log if split == "test" else patient_summary(cohort, "ln_seconds")
        t12.extend(table12_rows("A", split, "patient", "seconds", cohort, raw,
                                ["mean_prediction", "mean_reference", "mae", "rmse",
                                 "pearson_r", "spearman_rho"]))
        t12.extend(table12_rows("A", split, "patient", "ln_seconds", cohort, logged, ["mae"]))
        if split == "test":
            for scale, patient in [("seconds", raw), ("ln_seconds", logged)]:
                t12.extend(table12_rows("B", split, "patient", scale, test, patient, AGREEMENT_METRICS))
            for scale, estimates in hundred_draw_summary(test):
                t12.extend(table12_rows("B", split, "patient", scale, test, estimates, AGREEMENT_METRICS,
                                        cohort_name="100_draws_from_full_test",
                                        replicates=SENSITIVITY_REPLICATES, draws=PATIENT_DRAWS))
            for scale in ("seconds", "ln_seconds"):
                estimates = window_summary(test, scale)
                t12.extend(table12_rows("C", split, "window", scale, test, estimates, AGREEMENT_METRICS))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "table11.csv", t11)
    write_csv(args.output_dir / "table12.csv", t12)
    print(f"Wrote Tables 11 and 12 to {args.output_dir}. Frozen baseline: {np.exp(log_baseline):.10f} s.")


if __name__ == "__main__":
    main()
