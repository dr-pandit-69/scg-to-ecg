from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import requests

from .reporting import write_markdown


BASE_URL = "https://physionet.org/files/cebsdb/1.0.0"


def _request_text(session: requests.Session, filename: str) -> str:
    response = session.get(f"{BASE_URL}/{filename}", timeout=60)
    response.raise_for_status()
    return response.text


def parse_checksums(text: str) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            checksums[parts[1].lstrip("*")] = parts[0].lower()
    return checksums


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(
    session: requests.Session,
    filename: str,
    destination: Path,
    expected_hash: str | None,
) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (
        expected_hash is None or sha256(destination) == expected_hash
    ):
        return "already verified"

    partial = destination.with_suffix(destination.suffix + ".part")
    headers = {}
    mode = "wb"
    if partial.exists() and partial.stat().st_size:
        headers["Range"] = f"bytes={partial.stat().st_size}-"
        mode = "ab"
    response = session.get(
        f"{BASE_URL}/{filename}",
        headers=headers,
        stream=True,
        timeout=120,
    )
    response.raise_for_status()
    if mode == "ab" and response.status_code != 206:
        mode = "wb"
    with partial.open(mode) as handle:
        for chunk in response.iter_content(1024 * 1024):
            if chunk:
                handle.write(chunk)
    partial.replace(destination)
    if expected_hash is not None and sha256(destination) != expected_hash:
        destination.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for {filename}")
    return "downloaded"


def download_cebsdb(data_root: Path, output_dir: Path) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        checksum_text = _request_text(session, "SHA256SUMS.txt")
        checksums = parse_checksums(checksum_text)
        (data_root / "SHA256SUMS.txt").write_text(checksum_text, encoding="utf-8")
        statuses = []
        for filename, expected_hash in sorted(checksums.items()):
            status = _download_file(
                session,
                filename,
                data_root / filename,
                expected_hash,
            )
            statuses.append((filename, status))
            print(f"{filename}: {status}")

        for filename in ("RECORDS", "RECORDS.txt"):
            if filename not in checksums:
                text = _request_text(session, filename)
                (data_root / filename).write_text(text, encoding="utf-8")

    verified, errors = verify_cebsdb(data_root)
    lines = [
        "# CEBSDB Download Summary",
        "",
        f"- Destination: `{data_root}`",
        f"- Files processed: `{len(statuses)}`",
        f"- Files verified: `{verified}`",
        f"- Verification errors: `{len(errors)}`",
    ]
    if errors:
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {error}" for error in errors)
    report = write_markdown(
        output_dir,
        "dataset_download",
        f"verified-{verified}",
        "\n".join(lines),
    )
    if errors:
        raise ValueError(f"Dataset verification failed. See {report}")
    return report


def verify_cebsdb(data_root: Path) -> tuple[int, list[str]]:
    checksum_path = data_root / "SHA256SUMS.txt"
    if not checksum_path.exists():
        return 0, [f"Missing {checksum_path}"]
    checksums = parse_checksums(checksum_path.read_text(encoding="utf-8"))
    verified = 0
    errors: list[str] = []
    for filename, expected_hash in sorted(checksums.items()):
        path = data_root / filename
        if not path.exists():
            errors.append(f"Missing file: {filename}")
        elif sha256(path) != expected_hash:
            errors.append(f"Checksum mismatch: {filename}")
        else:
            verified += 1
    records = list(_record_ids(data_root))
    if len(records) != 60:
        errors.append(f"Expected 60 records, found {len(records)}")
    return verified, errors


def _record_ids(data_root: Path) -> Iterable[str]:
    for header in sorted(data_root.glob("[bmp][0-9][0-9][0-9].hea")):
        if header.with_suffix(".dat").exists():
            yield header.stem

