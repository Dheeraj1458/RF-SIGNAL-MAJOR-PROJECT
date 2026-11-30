"""Export real RadioML frames as upload-compatible test files.

For every modulation class and a set of SNR levels, frames are copied from the
ingested dataset (preferably from a split's held-out TEST subset) into
SAMPLES_DIR as both .npy (shape (2, 128): row 0 = I, row 1 = Q) and .csv
(I,Q columns with header). Nothing is synthesised: every file is an exact
dataset frame, and manifest.csv records its true class, SNR and dataset index
so predictions can be checked.

Usage (from backend/, after ingestion):
    python -m scripts.prepare_samples --dataset-id 1 --split-id 1
    python -m scripts.prepare_samples --dataset-id 1 --snrs -10 0 10 18 --per-cell 2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.data.store import load_processed, load_split
from app.data.uploads import parse_signal_file

DEFAULT_SNRS = (-10, 0, 10, 18)


def choose_snrs(available: list[int], requested: list[int] | None) -> list[int]:
    if requested:
        missing = sorted(set(requested) - set(available))
        if missing:
            raise SystemExit(f"SNR levels not in dataset: {missing}; available: {available}")
        return sorted(requested)
    picked = [s for s in DEFAULT_SNRS if s in available]
    if len(picked) >= 2:
        return picked
    # Dataset with another SNR grid: lowest, middle, highest.
    return sorted({available[0], available[len(available) // 2], available[-1]})


def export_samples(
    dataset_id: int,
    out_dir: Path,
    split_id: int | None = None,
    snrs: list[int] | None = None,
    per_cell: int = 2,
    seed: int = 0,
) -> list[dict]:
    data = load_processed(dataset_id)
    pool = np.arange(data.labels.shape[0])
    subset = "all"
    if split_id is not None:
        pool = load_split(dataset_id, split_id)["test"]
        subset = f"test (split {split_id})"
    available = sorted(int(s) for s in np.unique(data.snrs))
    chosen = choose_snrs(available, snrs)
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for c, cls in enumerate(data.classes):
        for snr in chosen:
            cell = pool[(data.labels[pool] == c) & (data.snrs[pool] == snr)]
            if cell.size == 0:
                continue
            for idx in np.sort(rng.choice(cell, size=min(per_cell, cell.size), replace=False)):
                frame = np.asarray(data.X[int(idx)], dtype=np.float32)
                stem = f"{cls}_snr{snr:+d}dB_idx{int(idx)}"
                npy_path, csv_path = out_dir / f"{stem}.npy", out_dir / f"{stem}.csv"
                np.save(npy_path, frame)
                np.savetxt(csv_path, frame.T, delimiter=",", header="I,Q", comments="", fmt="%.8e")
                # Each file must pass the same validator the API uses.
                for p in (npy_path, csv_path):
                    parse_signal_file(p.name, p.read_bytes())
                rows.append({
                    "file_npy": npy_path.name, "file_csv": csv_path.name, "true_class": cls, "snr_db": snr,
                    "dataset_id": dataset_id, "dataset_index": int(idx), "source_subset": subset,
                    "samples": frame.shape[1], "sha256_npy": hashlib.sha256(npy_path.read_bytes()).hexdigest(),
                })
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["file_npy"])
        w.writeheader()
        w.writerows(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export real dataset frames as test upload files")
    ap.add_argument("--dataset-id", type=int, required=True)
    ap.add_argument("--split-id", type=int, default=None, help="take frames from this split's TEST subset")
    ap.add_argument("--snrs", type=int, nargs="*", default=None, help=f"SNR levels (default {DEFAULT_SNRS})")
    ap.add_argument("--per-cell", type=int, default=2, help="frames per (class, SNR)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="output dir (default: SAMPLES_DIR)")
    a = ap.parse_args(argv)
    out = (a.out or get_settings().samples_dir).resolve()
    rows = export_samples(a.dataset_id, out, a.split_id, a.snrs, a.per_cell, a.seed)
    classes = sorted({r["true_class"] for r in rows})
    print(f"Wrote {len(rows)} frames x 2 formats to {out} ({len(classes)} classes); manifest.csv lists true labels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
