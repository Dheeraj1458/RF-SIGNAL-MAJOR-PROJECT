"""Download and extract RadioML 2016.10A.

Source   : DeepSig Inc. - https://www.deepsig.ai/datasets
Archive  : RML2016.10a.tar.bz2  ->  RML2016.10a_dict.pkl
Licence  : Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0),
           as stated by DeepSig. Non-commercial use only; attribute DeepSig and cite
           O'Shea & West, "Radio Machine Learning Dataset Generation with GNU Radio", GRCon 2016.

Usage (from backend/):
    python -m scripts.download_radioml                    # download + extract into DATASET_DIR
    python -m scripts.download_radioml --archive path.tar.bz2   # extract an already-downloaded archive
    python -m scripts.download_radioml --url <mirror-url> --sha256 <hex>

The archive is extracted safely: only the single expected .pkl member is written,
by name, so a crafted archive cannot write outside the dataset directory.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

from app.core.config import get_settings

DEFAULT_URL = os.environ.get("RADIOML_URL") or get_settings().radioml_url  # env var > backend/.env > default
ARCHIVE_NAME = "RML2016.10a.tar.bz2"
MEMBER_NAME = "RML2016.10a_dict.pkl"
LICENSE_NOTICE = (
    "RadioML 2016.10A (c) DeepSig Inc. - licensed CC BY-NC-SA 4.0 (non-commercial). "
    "Source and terms: https://www.deepsig.ai/datasets"
)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, timeout: float = 60.0) -> Path:
    """Stream `url` to `dest` (via a .part file); prints progress."""
    if not url.lower().startswith(("https://", "http://")):
        raise ValueError("Only http(s) URLs are supported")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "rf-signal-intelligence-dataset-setup"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme checked
        if resp.headers.get("Content-Type", "").lower().startswith("text/html"):
            # DeepSig screens direct downloads with a contact form (name / affiliation / email).
            raise GatedDownloadError(
                "The server returned an HTML page instead of the archive: DeepSig requires you to fill "
                "in their download form (https://www.deepsig.ai/datasets). Use the download link they "
                "e-mail you with --url, or download the archive in a browser and pass --archive <path>."
            )
        _stream(resp, tmp)
    tmp.replace(dest)
    return dest


class GatedDownloadError(RuntimeError):
    """The URL served a web page (registration form) rather than the dataset archive."""


def _stream(resp, tmp: Path) -> None:
    with open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while block := resp.read(1 << 20):
            out.write(block)
            done += len(block)
            if total:
                print(f"\r  {done / 2**20:7.1f} / {total / 2**20:.1f} MB ({100 * done / total:5.1f} %)", end="", flush=True)
            else:
                print(f"\r  {done / 2**20:7.1f} MB", end="", flush=True)
    print()


def extract_member(archive: Path, dest_dir: Path, member_name: str = MEMBER_NAME) -> Path:
    """Extract exactly one regular-file member (matched by basename) into dest_dir."""
    with tarfile.open(archive, mode="r:*") as tar:
        candidates = [m for m in tar.getmembers() if m.isfile() and Path(m.name).name == member_name]
        if not candidates:
            raise FileNotFoundError(f"{member_name} not found in {archive.name}")
        src = tar.extractfile(candidates[0])
        if src is None:
            raise FileNotFoundError(f"Could not read {member_name} from archive")
        target = dest_dir / member_name  # fixed name: no path components from the archive are used
        tmp = target.with_suffix(".pkl.part")
        with src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, length=1 << 20)
        tmp.replace(target)
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download / extract RadioML 2016.10A")
    ap.add_argument("--url", default=DEFAULT_URL, help="archive URL (RADIOML_URL in .env)")
    ap.add_argument("--archive", type=Path, help="use an existing .tar.bz2 instead of downloading")
    ap.add_argument("--dest", type=Path, default=None, help="dataset directory (default: DATASET_DIR)")
    ap.add_argument("--sha256", default=None, help="expected SHA-256 of the archive (optional)")
    ap.add_argument("--keep-archive", action="store_true", help="keep the downloaded archive")
    ap.add_argument("--force", action="store_true", help="re-download / overwrite existing files")
    ap.add_argument("--no-verify", action="store_true", help="skip loading the extracted pickle")
    a = ap.parse_args(argv)

    dest_dir = (a.dest or get_settings().dataset_dir).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / MEMBER_NAME
    print(LICENSE_NOTICE)

    if target.is_file() and not a.force:
        print(f"Already present: {target} (use --force to replace)")
    else:
        archive = a.archive
        downloaded = False
        if archive is None:
            archive = dest_dir / ARCHIVE_NAME
            if not archive.is_file() or a.force:
                print(f"Downloading {a.url}")
                try:
                    download(a.url, archive)
                except Exception as exc:  # noqa: BLE001
                    print(f"\nDownload failed: {exc}\n"
                          "Download RML2016.10a.tar.bz2 manually from https://www.deepsig.ai/datasets "
                          "and run:  python -m scripts.download_radioml --archive <path>", file=sys.stderr)
                    return 1
                downloaded = True
        digest = sha256_file(archive)
        print(f"Archive SHA-256: {digest}")
        if a.sha256 and digest.lower() != a.sha256.lower():
            print("SHA-256 mismatch - refusing to extract.", file=sys.stderr)
            return 2
        print(f"Extracting {MEMBER_NAME} -> {dest_dir}")
        extract_member(archive, dest_dir)
        if downloaded and not a.keep_archive:
            archive.unlink(missing_ok=True)

    if not a.no_verify:
        from app.data.radioml import inspect_file

        info = inspect_file(target)
        print(f"Verified: {info['total_frames']} frames, classes {info['classes_present']}, "
              f"SNR {info['snr_values_db'][0]}..{info['snr_values_db'][-1]} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
