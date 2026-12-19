"""Reproduce the two class partitions, then fit independent size bands on a training split."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
COLS = ["stature", "waistcircumference", "chestcircumference", "sleeveoutseam", "weightkg"]
NAMES = ["height_cm", "waist_cm", "chest_cm", "sleeve_cm", "weight_kg"]


def partition(training, evaluation, k, starts):
    scaler = StandardScaler().fit(training)
    fit = KMeans(n_clusters=k, random_state=42, n_init=starts).fit(scaler.transform(training))
    order = np.argsort(fit.cluster_centers_[:, 1])
    centers = scaler.inverse_transform(fit.cluster_centers_[order])
    rank = order.argsort()
    return centers, rank[fit.labels_], rank[fit.predict(scaler.transform(evaluation))]


def train(path):
    frame = pd.read_csv(path, encoding="latin1", usecols=COLS)
    sample = frame[COLS].to_numpy(dtype=float) / 10
    assert sample.shape == (4082, 5) and np.isfinite(sample).all()
    lab = []
    for k in [4, 5]:
        centers, labels, _ = partition(sample, sample, k, 1)
        for i, count in enumerate(np.bincount(labels)):
            lab.append(
                {
                    "sizes": k,
                    "band": ["S", "M", "L", "XL", "XXL"][i],
                    "records": count,
                    "waist_cm": centers[i, 1],
                }
            )
    pd.DataFrame(lab).to_csv(ROOT / "data/lab.csv", index=False, float_format="%.3f")
    tr, va = train_test_split(sample, test_size=0.20, random_state=42)
    rows = []
    sensitivity = []
    for k in range(3, 8):
        centers, bands, check = partition(tr, va, k, 20)
        # Test scale and initialisation sensitivity on the same validation observations.
        transformed = StandardScaler().fit(tr).transform(va)
        raw = KMeans(n_clusters=k, n_init=20, random_state=42).fit(tr).predict(va)
        seeds = []
        scaler = StandardScaler().fit(tr)
        for seed in range(10):
            alt = KMeans(n_clusters=k, n_init=1, random_state=seed).fit(scaler.transform(tr))
            seeds.append(adjusted_rand_score(check, alt.predict(transformed)))
        sensitivity.append(
            {
                "sizes": k,
                "silhouette": silhouette_score(transformed, check),
                "init_min_ari": min(seeds),
                "init_mean_ari": np.mean(seeds),
                "unscaled_ari": adjusted_rand_score(check, raw),
            }
        )
        for j, c in enumerate(centers):
            distances = np.abs(va[check == j] - c)
            # These are planning tolerances, not garment specifications.
            outside = (distances[:, [1, 2, 3]] > [5, 5, 3]).any(axis=1)
            rows.append(
                dict(
                    sizes=k,
                    band=j + 1,
                    training=sum(bands == j),
                    validation=len(distances),
                    exceptions=outside.sum(),
                    waist_abs_sum=distances[:, 1].sum(),
                    chest_abs_sum=distances[:, 2].sum(),
                    sleeve_abs_sum=distances[:, 3].sum(),
                    **dict(zip(NAMES, c)),
                )
            )
    pd.DataFrame(sensitivity).to_csv(ROOT / "data/stability.csv", index=False, float_format="%.7f")
    pd.DataFrame(rows).to_csv(ROOT / "data/bands.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    train(p.parse_args().csv)
