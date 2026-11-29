"""Fetch a few subjects of the Van Criekinge et al. (2023) gait dataset (CC0, figshare).

    python fetch_van_criekinge.py OUTPUT_FOLDER [--subjects 3 | --names SUBJ01 SUBJ02] [--list]

The dataset's C3D files come as one zip per group (138 able-bodied adults: 463 MB). This
reads the zip's directory and then only the entries of the chosen subjects, with HTTP range
requests, so a few subjects cost tens of MB instead of the whole zip. Standard library only.

Dataset: T. Van Criekinge, W. Saeys, S. Truijen, L. Vereeck, L. H. Sloot, A. Hallemans (2023).
A full-body motion capture gait dataset of 138 able-bodied adults across the life span and 50
stroke survivors. Scientific Data 10, 852. https://doi.org/10.1038/s41597-023-02767-y
Files: https://doi.org/10.6084/m9.figshare.c.6503791 (C3D: CC0).

The output folder must be outside the OpenMotionLabel repository: no recordings go into it.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

URL = "https://ndownloader.figshare.com/files/42450060"
"""138_HealthyPiG.zip: the C3D files of the 138 able-bodied adults."""
REPO = Path(__file__).resolve().parents[2]
USER_AGENT = "OpenMotionLabel-dataset-fetch/1.0"


def _open(request: urllib.request.Request, timeout: float):  # type: ignore[no-untyped-def]
    """urlopen, tried three times: storage servers sometimes reset a connection."""
    for attempt in range(3):
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise AssertionError("unreachable")


class RemoteFile:
    """Byte ranges of a file served over HTTP (the redirect is followed once)."""

    def __init__(self, url: str) -> None:
        # figshare refuses HEAD; a one-byte GET gives the storage URL and the size.
        request = urllib.request.Request(
            url, headers={"Range": "bytes=0-0", "User-Agent": USER_AGENT}
        )
        with _open(request, timeout=60) as response:
            if response.status != 206:
                raise RuntimeError(
                    f"the server does not serve byte ranges (HTTP {response.status})"
                )
            self.url = response.geturl()
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
            response.read()
        self.downloaded = 1

    def read(self, start: int, length: int) -> bytes:
        if length <= 0:
            return b""
        end = start + length - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT}
        )
        with _open(request, timeout=120) as response:
            if response.status != 206:
                raise RuntimeError(f"the server ignored the byte range (HTTP {response.status})")
            data = response.read()
        if len(data) != length:
            raise RuntimeError(f"asked for {length} bytes at {start}, got {len(data)}")
        self.downloaded += len(data)
        return data


def central_directory(remote: RemoteFile) -> list[dict]:
    """The zip's entries: name, sizes, compression method and local header offset."""
    tail = remote.read(max(0, remote.size - 66_000), min(remote.size, 66_000))
    at = tail.rfind(b"PK\x05\x06")
    if at < 0:
        raise RuntimeError("no end-of-central-directory record: not a zip file?")
    _, _, _, _, count, size, offset, _ = struct.unpack("<4s4H2LH", tail[at : at + 22])
    if offset == 0xFFFFFFFF or count == 0xFFFF:  # ZIP64
        locator = tail.rfind(b"PK\x06\x07", 0, at)
        (record,) = struct.unpack("<Q", tail[locator + 8 : locator + 16])
        z64 = remote.read(record, 56)
        count, size, offset = struct.unpack("<QQQ", z64[32:56])
    data = remote.read(offset, size)
    entries, position = [], 0
    for _ in range(count):
        fields = struct.unpack("<4s6H3L5H2L", data[position : position + 46])
        method, compressed, uncompressed = fields[4], fields[8], fields[9]
        name_length, extra_length, comment_length, local = (
            fields[10],
            fields[11],
            fields[12],
            fields[16],
        )
        name = data[position + 46 : position + 46 + name_length].decode("utf-8", "replace")
        extra = data[position + 46 + name_length : position + 46 + name_length + extra_length]
        if 0xFFFFFFFF in (compressed, uncompressed, local):  # ZIP64 extended information
            values = iter(
                struct.unpack(f"<{len(extra[4:]) // 8}Q", extra[4 : 4 + 8 * (len(extra[4:]) // 8)])
            )
            if uncompressed == 0xFFFFFFFF:
                uncompressed = next(values)
            if compressed == 0xFFFFFFFF:
                compressed = next(values)
            if local == 0xFFFFFFFF:
                local = next(values)
        entries.append(
            {
                "name": name,
                "method": method,
                "compressed": compressed,
                "size": uncompressed,
                "offset": local,
            }
        )
        position += 46 + name_length + extra_length + comment_length
    return entries


def extract(remote: RemoteFile, entry: dict, target: Path) -> None:
    header = remote.read(entry["offset"], 30)
    name_length, extra_length = struct.unpack("<2H", header[26:30])
    start = entry["offset"] + 30 + name_length + extra_length
    raw = remote.read(start, entry["compressed"])
    if entry["method"] == 0:
        data = raw
    elif entry["method"] == 8:
        data = zlib.decompress(raw, -15)
    else:
        raise RuntimeError(f"{entry['name']}: compression method {entry['method']} not supported")
    if len(data) != entry["size"]:
        raise RuntimeError(f"{entry['name']}: {len(data)} bytes instead of {entry['size']}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def subject_of(name: str) -> str | None:
    parts = [p for p in name.split("/") if p]
    return parts[-2] if len(parts) >= 2 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output", type=Path, help="folder to write the subjects into")
    parser.add_argument(
        "--subjects", type=int, default=3, help="how many subjects (the first ones)"
    )
    parser.add_argument("--names", nargs="*", help="these subject folders instead")
    parser.add_argument("--list", action="store_true", help="only list the subjects")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == REPO or REPO in output.parents:
        print(f"refusing to write recordings inside the repository ({REPO})", file=sys.stderr)
        return 2
    remote = RemoteFile(URL)
    entries = [e for e in central_directory(remote) if e["name"].lower().endswith(".c3d")]
    subjects = sorted({s for e in entries if (s := subject_of(e["name"]))})
    if args.list:
        for s in subjects:
            files = [e for e in entries if subject_of(e["name"]) == s]
            print(f"{s}: {len(files)} files, {sum(e['size'] for e in files) / 1e6:.1f} MB")
        print(f"(read {remote.downloaded / 1e6:.2f} MB of {remote.size / 1e6:.0f} MB)")
        return 0
    chosen = args.names or subjects[: args.subjects]
    for entry in entries:
        if subject_of(entry["name"]) in chosen:
            target = output / entry["name"]
            if target.is_file() and target.stat().st_size == entry["size"]:
                continue
            extract(remote, entry, target)
            print(f"{entry['name']}  {entry['size'] / 1e6:.1f} MB")
    print(
        f"read {remote.downloaded / 1e6:.1f} MB of the {remote.size / 1e6:.0f} MB zip into {output}"
    )
    return 0


if __name__ == "__main__":
    os.umask(0o022)
    sys.exit(main())
