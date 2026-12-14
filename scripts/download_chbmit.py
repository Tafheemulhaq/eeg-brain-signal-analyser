"""Resumable downloader for the CHB-MIT 5-subject seizure subset.

Downloads ONLY:
- chbXX-summary.txt
- Seizure-containing .edf files listed in PhysioNet's RECORDS-WITH-SEIZURES
for subjects chb01, chb02, chb03, chb05, and chb08 into data/raw/chbmit/.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 64 * 1024  # 64 KB


def _get_config() -> tuple[list[str], str, Path]:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.config import ALL_SUBJECTS, CHBMIT_BASE_URL, RAW_CHBMIT_DIR

    return ALL_SUBJECTS, CHBMIT_BASE_URL, RAW_CHBMIT_DIR


def fetch_text(url: str, timeout: float = 30.0) -> str:
    """Fetch a UTF-8 text resource from PhysioNet."""
    req = urllib.request.Request(url, headers={"User-Agent": "eeg-ai-pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def filter_seizure_records(records_text: str, subjects: list[str]) -> list[str]:
    """Filter RECORDS-WITH-SEIZURES paths down to target subjects."""
    target_set = set(subjects)
    selected: list[str] = []
    for raw_line in records_text.splitlines():
        rel_path = raw_line.strip().lstrip("/")
        if not rel_path:
            continue
        subject = rel_path.split("/", 1)[0]
        if subject in target_set:
            selected.append(rel_path)
    return selected


def download_resumable(url: str, dest_path: Path, timeout: float = 60.0) -> None:
    """Download url to dest_path using a .part file and HTTP Range resume."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"[skip] Already exists: {dest_path}")
        return

    part_path = dest_path.with_name(f"{dest_path.name}.part")
    existing_bytes = part_path.stat().st_size if part_path.exists() else 0

    headers = {"User-Agent": "eeg-ai-pipeline/1.0"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"
        print(f"[resume] {dest_path.name} from {existing_bytes} bytes")
    else:
        print(f"[download] {dest_path.name}")

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            mode = "ab" if (status == 206 and existing_bytes > 0) else "wb"
            with part_path.open(mode) as out_file:
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out_file.write(chunk)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and part_path.exists() and existing_bytes > 0:
            # Partial file already reached full remote size
            pass
        else:
            raise

    os.replace(part_path, dest_path)
    print(f"[done] Saved {dest_path}")


def download_chbmit_subset(
    subjects: list[str] | None = None,
    output_dir: Path | None = None,
    base_url: str | None = None,
    dry_run: bool = False,
) -> list[Path]:
    """Download summary files and seizure EDFs for the selected CHB-MIT subjects."""
    default_subjects, default_base_url, default_raw_dir = _get_config()
    target_subjects = subjects if subjects is not None else default_subjects
    resolved_dir = Path(output_dir) if output_dir is not None else default_raw_dir
    resolved_url = base_url if base_url is not None else default_base_url

    records_url = f"{resolved_url}/RECORDS-WITH-SEIZURES"
    records_text = fetch_text(records_url)
    seizure_records = filter_seizure_records(records_text, target_subjects)

    rel_targets: list[str] = [f"{sub}/{sub}-summary.txt" for sub in target_subjects]
    rel_targets.extend(seizure_records)

    planned_paths: list[Path] = []
    for rel_path in rel_targets:
        dest = resolved_dir / rel_path
        planned_paths.append(dest)
        if dry_run:
            print(f"[dry-run] {resolved_url}/{rel_path} -> {dest}")
        else:
            download_resumable(f"{resolved_url}/{rel_path}", dest)

    return planned_paths


def main(argv: list[str] | None = None) -> int:
    default_subjects, _, _ = _get_config()
    parser = argparse.ArgumentParser(
        description="Resumable CHB-MIT seizure subset downloader."
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=default_subjects,
        help="Subject IDs to download (default: chb01 chb02 chb03 chb05 chb08).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List target URLs and local paths without downloading.",
    )
    args = parser.parse_args(argv)
    download_chbmit_subset(subjects=args.subjects, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
