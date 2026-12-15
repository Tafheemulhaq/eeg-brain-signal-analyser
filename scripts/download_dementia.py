"""Lightweight HTTPS downloader for NEMAR on004504 (OpenNeuro ds004504).

Downloads directly from NEMAR's static HTTPS mirror without requiring git-annex,
datalad, or the nemar CLI, and skips derivatives/.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNK_SIZE = 64 * 1024  # 64 KB
RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


def _get_config() -> tuple[str, Path]:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from src.config import ON004504_BASE_URL, RAW_ON004504_DIR

    return ON004504_BASE_URL, RAW_ON004504_DIR


def download_file_resumable(
    url: str,
    dest_path: Path,
    timeout: float = 60.0,
    max_retries: int = 3,
    allow_404: bool = False,
) -> bool:
    """Download url to dest_path using .part resume, skip-if-exists, and backoff retries.

    Returns True if the file exists/downloaded, False if allow_404=True and HTTP 404.
    """
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"[skip] Already exists: {dest_path.name}")
        return True

    part_path = dest_path.with_name(f"{dest_path.name}.part")

    for attempt in range(1, max_retries + 1):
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
            os.replace(part_path, dest_path)
            return True
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and allow_404:
                if part_path.exists():
                    part_path.unlink()
                return False
            if exc.code == 416 and part_path.exists() and existing_bytes > 0:
                os.replace(part_path, dest_path)
                return True
            if exc.code in RETRYABLE_HTTP_CODES and attempt < max_retries:
                wait_sec = 2**attempt
                print(
                    f"[retry] HTTP {exc.code} on {dest_path.name}, retrying in {wait_sec}s..."
                )
                time.sleep(wait_sec)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < max_retries:
                wait_sec = 2**attempt
                print(
                    f"[retry] Network error ({exc}) on {dest_path.name}, retrying in {wait_sec}s..."
                )
                time.sleep(wait_sec)
                continue
            raise

    return False


def parse_participants_tsv(
    tsv_path: Path,
    mode: str = "binary",
) -> list[dict[str, str]]:
    """Parse participants.tsv and filter by binary (A, C) or multiclass (A, F, C)."""
    allowed_groups = {"A", "C"} if mode == "binary" else {"A", "F", "C"}
    rows: list[dict[str, str]] = []
    with Path(tsv_path).open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            pid = (row.get("participant_id") or "").strip()
            group = (row.get("Group") or "").strip().upper()
            if pid and group in allowed_groups:
                rows.append(
                    {
                        "participant_id": pid,
                        "Group": group,
                        "Age": (row.get("Age") or "").strip(),
                        "Gender": (row.get("Gender") or "").strip(),
                        "MMSE": (row.get("MMSE") or "").strip(),
                    }
                )
    return rows


def download_on004504(
    mode: str = "binary",
    limit: int | None = None,
    output_dir: Path | None = None,
    base_url: str | None = None,
    dry_run: bool = False,
) -> list[Path]:
    """Download participants.tsv and resting-state EEG (.set + optional .fdt) files."""
    if mode not in {"binary", "multiclass"}:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'binary' or 'multiclass'.")

    default_url, default_dir = _get_config()
    resolved_dir = Path(output_dir) if output_dir is not None else default_dir
    resolved_url = (base_url or default_url).rstrip("/")

    participants_path = resolved_dir / "participants.tsv"
    participants_url = f"{resolved_url}/participants.tsv"
    if dry_run and not participants_path.exists():
        print(f"[dry-run] Would fetch {participants_url} -> {participants_path}")
        return []

    download_file_resumable(participants_url, participants_path)
    subjects = parse_participants_tsv(participants_path, mode=mode)
    if limit is not None:
        subjects = subjects[: max(0, int(limit))]

    print(
        f"[download-dementia] Mode={mode} | Selected {len(subjects)} subjects "
        f"into {resolved_dir}"
    )

    downloaded: list[Path] = []
    total = len(subjects)
    for idx, row in enumerate(subjects, start=1):
        pid = row["participant_id"]
        group = row["Group"]
        print(f"  [{idx}/{total}] {pid} (Group={group})")
        set_rel = f"{pid}/eeg/{pid}_task-eyesclosed_eeg.set"
        fdt_rel = f"{pid}/eeg/{pid}_task-eyesclosed_eeg.fdt"
        set_dest = resolved_dir / set_rel
        fdt_dest = resolved_dir / fdt_rel

        if dry_run:
            print(f"    [dry-run] {resolved_url}/{set_rel}")
            downloaded.append(set_dest)
            continue

        download_file_resumable(f"{resolved_url}/{set_rel}", set_dest)
        download_file_resumable(
            f"{resolved_url}/{fdt_rel}", fdt_dest, allow_404=True
        )
        downloaded.append(set_dest)

    return downloaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Lightweight HTTPS downloader for NEMAR on004504 (ds004504)."
    )
    parser.add_argument(
        "--mode",
        choices=["binary", "multiclass"],
        default="binary",
        help="Download AD+CN (binary, 65 subjects) or AD+FTD+CN (multiclass, 88 subjects).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of subjects to download.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List target files without downloading.",
    )
    args = parser.parse_args(argv)
    download_on004504(mode=args.mode, limit=args.limit, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
