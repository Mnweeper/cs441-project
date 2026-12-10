"""Fetch individual members of a remote zip archive with HTTP range requests.

The FMA audio archives are 22 GB (`fma_medium.zip`) or 93 GB (`fma_large.zip`)
single files served from a mirror that gives us ~0.6 MB/s.  We only need the
~4.7k tracks in our training pool (~4.2 GB), so downloading a whole archive
would waste >80% of the time budget.

This module reads the zip central directory with a couple of range requests,
then downloads only the members we ask for.  Decompression is plain
``zlib``/``stored`` handling, and every member is verified against the size and
CRC32 recorded in the central directory.

    python -m src.data.download \
        --pool data/processed/pool.csv \
        --url https://os.unil.cloud.switch.ch/fma/fma_medium.zip \
        --out data/raw/fma_medium --workers 4
"""

from __future__ import annotations

import argparse
import bz2
import csv
import http.client
import io
import sys
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

EOCD_SIG = b"PK\x05\x06"
ZIP64_EOCD_LOCATOR_SIG = b"PK\x06\x07"
ZIP64_EOCD_SIG = b"PK\x06\x06"
CENTRAL_DIR_SIG = b"PK\x01\x02"
LOCAL_HEADER_SIG = b"PK\x03\x04"


class RangeFetcher(Protocol):
    """Minimal interface so the zip reader works over HTTP or a local file."""

    size: int

    def fetch(self, start: int, end: int) -> bytes:
        """Return bytes in the inclusive range [start, end]."""


class HTTPRangeFetcher:
    """Byte-range reader for a single HTTP(S) resource."""

    def __init__(self, url: str, *, timeout: float = 120.0, retries: int = 3) -> None:
        self.url = url
        self.timeout = timeout
        self.retries = retries
        self._lock = threading.Lock()
        self.bytes_fetched = 0
        self.size = self._probe_size()

    def _probe_size(self) -> int:
        req = urllib.request.Request(self.url, method="HEAD")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            length = resp.headers.get("Content-Length")
            if length:
                return int(length)
        # Fall back to a one-byte range request if HEAD is not supported.
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            content_range = resp.headers.get("Content-Range", "")
            if "/" not in content_range:
                raise RuntimeError(f"server does not expose size for {self.url}")
            return int(content_range.rsplit("/", 1)[1])

    def fetch(self, start: int, end: int) -> bytes:
        if start < 0 or end >= self.size or end < start:
            raise ValueError(f"bad range [{start}, {end}] for size {self.size}")
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    if resp.status != 206:
                        raise RuntimeError(f"expected 206 Partial Content, got {resp.status}")
                    data = resp.read()
                if len(data) != end - start + 1:
                    raise RuntimeError(f"short read: got {len(data)} of {end - start + 1} bytes")
                with self._lock:
                    self.bytes_fetched += len(data)
                return data
            except (urllib.error.URLError, http.client.HTTPException, RuntimeError) as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"range request [{start}, {end}] failed after {self.retries} tries") from last_error


class LocalRangeFetcher:
    """Byte-range reader over a local file; used by the tests and offline runs."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.size = self.path.stat().st_size

    def fetch(self, start: int, end: int) -> bytes:
        with self.path.open("rb") as fh:
            fh.seek(start)
            data = fh.read(end - start + 1)
        if len(data) != end - start + 1:
            raise ValueError(f"short read from {self.path}: [{start}, {end}]")
        return data


@dataclass(frozen=True, slots=True)
class ZipMember:
    name: str
    header_offset: int
    compress_size: int
    file_size: int
    method: int
    crc32: int


class RemoteZip:
    """Read-only view over a zip archive exposed through a :class:`RangeFetcher`."""

    def __init__(self, fetcher: RangeFetcher, *, tail_bytes: int = 128 * 1024) -> None:
        self.fetcher = fetcher
        self.members: dict[str, ZipMember] = {}
        self._load_central_directory(tail_bytes)

    # --- central directory -------------------------------------------------
    def _load_central_directory(self, tail_bytes: int) -> None:
        tail_start = max(0, self.fetcher.size - tail_bytes)
        tail = self.fetcher.fetch(tail_start, self.fetcher.size - 1)
        eocd_pos = tail.rfind(EOCD_SIG)
        if eocd_pos < 0:
            raise RuntimeError("end-of-central-directory record not found; not a zip archive?")
        eocd = tail[eocd_pos : eocd_pos + 22]
        cd_size = int.from_bytes(eocd[12:16], "little")
        cd_offset = int.from_bytes(eocd[16:20], "little")

        # zip64: offsets/sizes are 0xFFFFFFFF and live in the zip64 records.
        locator_pos = tail.rfind(ZIP64_EOCD_LOCATOR_SIG)
        if cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF or locator_pos >= 0:
            if locator_pos >= 0:
                z64_offset = int.from_bytes(tail[locator_pos + 8 : locator_pos + 16], "little")
                z64 = self.fetcher.fetch(z64_offset, z64_offset + 55)
                if z64[:4] != ZIP64_EOCD_SIG:
                    raise RuntimeError("invalid zip64 end-of-central-directory record")
                cd_size = int.from_bytes(z64[40:48], "little")
                cd_offset = int.from_bytes(z64[48:56], "little")

        cd = self.fetcher.fetch(cd_offset, cd_offset + cd_size - 1)
        self.members = self._parse_central_directory(cd)

    @staticmethod
    def _parse_central_directory(cd: bytes) -> dict[str, ZipMember]:
        members: dict[str, ZipMember] = {}
        pos = 0
        while pos + 46 <= len(cd):
            if cd[pos : pos + 4] != CENTRAL_DIR_SIG:
                break
            method = int.from_bytes(cd[pos + 10 : pos + 12], "little")
            crc = int.from_bytes(cd[pos + 16 : pos + 20], "little")
            csize = int.from_bytes(cd[pos + 20 : pos + 24], "little")
            usize = int.from_bytes(cd[pos + 24 : pos + 28], "little")
            namelen = int.from_bytes(cd[pos + 28 : pos + 30], "little")
            extralen = int.from_bytes(cd[pos + 30 : pos + 32], "little")
            commentlen = int.from_bytes(cd[pos + 32 : pos + 34], "little")
            header_offset = int.from_bytes(cd[pos + 42 : pos + 46], "little")
            name = cd[pos + 46 : pos + 46 + namelen].decode("utf-8", errors="replace")
            extra = cd[pos + 46 + namelen : pos + 46 + namelen + extralen]

            if 0xFFFFFFFF in (csize, usize, header_offset):
                usize, csize, header_offset = _apply_zip64_extra(extra, usize, csize, header_offset)

            members[name] = ZipMember(
                name=name,
                header_offset=header_offset,
                compress_size=csize,
                file_size=usize,
                method=method,
                crc32=crc,
            )
            pos += 46 + namelen + extralen + commentlen
        if not members:
            raise RuntimeError("central directory parsed to zero members")
        return members

    # --- member access -----------------------------------------------------
    def read(self, name: str, *, slack: int = 128) -> bytes:
        """Return the decompressed bytes of one member, verifying size and CRC."""
        member = self.members[name]
        # One request usually covers header + name + extra + payload.  We ask for
        # `slack` extra bytes because the local extra field may differ in length
        # from the central-directory one, then trim using the local header.
        request_end = min(
            self.fetcher.size - 1,
            member.header_offset + 30 + len(member.name) + slack + member.compress_size,
        )
        blob = self.fetcher.fetch(member.header_offset, request_end)
        if blob[:4] != LOCAL_HEADER_SIG:
            raise RuntimeError(f"bad local header for {name}")
        namelen = int.from_bytes(blob[26:28], "little")
        extralen = int.from_bytes(blob[28:30], "little")
        data_start = 30 + namelen + extralen
        data = blob[data_start : data_start + member.compress_size]
        if len(data) != member.compress_size:
            raise RuntimeError(f"short payload for {name}: {len(data)} != {member.compress_size}")

        if member.method == 0:  # stored
            raw = data
        elif member.method == 8:  # deflate
            raw = zlib.decompress(data, -15)
        elif member.method == 12:  # bzip2 (the FMA metadata archive uses this)
            raw = bz2.decompress(data)
        else:
            raise RuntimeError(
                f"unsupported compression method {member.method} for {name} "
                "(supported: stored, deflate, bzip2)"
            )

        if len(raw) != member.file_size:
            raise RuntimeError(f"size mismatch for {name}: {len(raw)} != {member.file_size}")
        if zlib.crc32(raw) & 0xFFFFFFFF != member.crc32:
            raise RuntimeError(f"CRC mismatch for {name}")
        return raw

    def extract(self, names: Iterable[str], out_dir: Path, *, skip_existing: bool = True) -> dict[str, str]:
        """Write members under ``out_dir`` preserving their archive-relative paths."""
        status: dict[str, str] = {}
        for name in names:
            target = out_dir / name
            if skip_existing and target.exists() and target.stat().st_size == self.members[name].file_size:
                status[name] = "skipped"
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(self.read(name))
            tmp.replace(target)
            status[name] = "ok"
        return status


def _apply_zip64_extra(extra: bytes, usize: int, csize: int, header_offset: int) -> tuple[int, int, int]:
    """Read the 0x0001 zip64 extra field, which stores values in a fixed order."""
    pos = 0
    while pos + 4 <= len(extra):
        field_id = int.from_bytes(extra[pos : pos + 2], "little")
        field_len = int.from_bytes(extra[pos + 2 : pos + 4], "little")
        body = extra[pos + 4 : pos + 4 + field_len]
        if field_id == 0x0001:
            cursor = 0
            if usize == 0xFFFFFFFF and cursor + 8 <= len(body):
                usize = int.from_bytes(body[cursor : cursor + 8], "little")
                cursor += 8
            if csize == 0xFFFFFFFF and cursor + 8 <= len(body):
                csize = int.from_bytes(body[cursor : cursor + 8], "little")
                cursor += 8
            if header_offset == 0xFFFFFFFF and cursor + 8 <= len(body):
                header_offset = int.from_bytes(body[cursor : cursor + 8], "little")
            return usize, csize, header_offset
        pos += 4 + field_len
    raise RuntimeError("zip64 extra field missing for a 64-bit member")


def _read_pool(pool_csv: Path) -> list[tuple[int, str]]:
    with pool_csv.open(newline="") as fh:
        return [(int(row["track_id"]), row["audio_relpath"]) for row in csv.DictReader(fh)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, default=Path("data/processed/pool.csv"))
    ap.add_argument("--url", default="https://os.unil.cloud.switch.ch/fma/fma_medium.zip")
    ap.add_argument("--out", type=Path, default=Path("data/raw/fma_medium"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only fetch the first N tracks (smoke test)")
    ap.add_argument("--archive-prefix", default="", help="top-level folder inside the archive, if it cannot be detected")
    args = ap.parse_args(argv)

    pool = _read_pool(args.pool)
    if args.limit:
        pool = pool[: args.limit]

    fetcher = HTTPRangeFetcher(args.url)
    print(f"archive size: {fetcher.size / 1e9:.2f} GB")
    remote = RemoteZip(fetcher)
    print(f"members in archive: {len(remote.members)}")

    # FMA archives nest everything under one top-level folder (e.g. "fma_medium/").
    prefixes = {name.split("/", 1)[0] for name in remote.members if "/" in name}
    prefix = f"{prefixes.pop()}/" if len(prefixes) == 1 else args.archive_prefix
    print(f"archive prefix: {prefix!r}")

    wanted = [(tid, rel, prefix + rel) for tid, rel in pool if prefix + rel in remote.members]
    missing = len(pool) - len(wanted)
    print(f"pool tracks: {len(pool)} | present in archive: {len(wanted)} | missing: {missing}")
    if not wanted:
        print("nothing to fetch", file=sys.stderr)
        return 1

    todo = [
        (tid, rel, member)
        for tid, rel, member in wanted
        if not ((args.out / rel).exists() and (args.out / rel).stat().st_size > 0)
    ]
    print(f"already on disk: {len(wanted) - len(todo)} | to fetch: {len(todo)}")

    done = 0
    failed: list[tuple[int, str]] = []
    started = time.time()
    lock = threading.Lock()

    def work(item: tuple[int, str, str]) -> tuple[int, str]:
        track_id, rel, member = item
        target = args.out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        tmp.write_bytes(remote.read(member))
        tmp.replace(target)
        return track_id, "ok"

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool_exec:
        futures = {pool_exec.submit(work, item): item for item in todo}
        for future in as_completed(futures):
            item = futures[future]
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - report and keep going
                failed.append(item)
                print(f"  FAILED {item[1]}: {exc}", file=sys.stderr)
            with lock:
                done += 1
                if done % 50 == 0 or done == len(todo):
                    elapsed = time.time() - started
                    rate = fetcher.bytes_fetched / max(elapsed, 1e-9) / 1e6
                    eta = (len(todo) - done) * elapsed / max(done, 1) / 60
                    print(
                        f"  {done}/{len(todo)} files | {fetcher.bytes_fetched / 1e9:.2f} GB "
                        f"| {rate:.2f} MB/s | ETA {eta:.0f} min",
                        flush=True,
                    )

    index_path = args.out.parent / "audio_index.csv"
    with index_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["track_id", "audio_relpath", "bytes", "status"])
        for track_id, rel, _member in wanted:
            path = args.out / rel
            ok = path.exists() and path.stat().st_size > 0
            writer.writerow([track_id, rel, path.stat().st_size if ok else 0, "ok" if ok else "missing"])

    print(f"done: {len(todo) - len(failed)} fetched, {len(failed)} failed, {fetcher.bytes_fetched / 1e9:.2f} GB downloaded")
    print(f"wrote {index_path}")
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
