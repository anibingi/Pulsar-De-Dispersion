#!/usr/bin/env python3
"""Download the real GBT L-band pulsar filterbank used by this project.

The file is the sample observation distributed with Scott Ransom's PRESTO search
tutorial: a SIGPROC filterbank recorded with the Green Bank Telescope at L-band.

Usage:
    python src/python/fetch_data.py                 # default URL -> data/raw/
    python src/python/fetch_data.py --force         # re-download
    python src/python/fetch_data.py --url <URL> --out data/raw/other.fil
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URLS = (
    "https://www.cv.nrao.edu/~sransom/GBT_Lband_PSR.fil",
    "http://www.cv.nrao.edu/~sransom/GBT_Lband_PSR.fil",
)
DEFAULT_OUT = REPO_ROOT / "data" / "raw" / "GBT_Lband_PSR.fil"
USER_AGENT = "pulsar-dedispersion-fetch/1.0 (python urllib)"


def _human(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024.0:
            return f"{nbytes:6.1f} {unit}"
        nbytes /= 1024.0
    return f"{nbytes:6.1f} TB"


def download(url: str, dest: Path, timeout: float = 60.0) -> int:
    """Stream ``url`` into ``dest`` (via a .part file). Returns bytes written."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    t0 = time.time()
    written = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        chunk = 1 << 16
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            fh.write(buf)
            written += len(buf)
            rate = written / max(time.time() - t0, 1e-6)
            if total:
                pct = 100.0 * written / total
                sys.stdout.write(f"\r  {pct:5.1f}%  {_human(written)} / {_human(total)}  ({_human(rate)}/s)")
            else:
                sys.stdout.write(f"\r  {_human(written)}  ({_human(rate)}/s)")
            sys.stdout.flush()
    sys.stdout.write("\n")
    if total and written != total:
        tmp.unlink(missing_ok=True)
        raise IOError(f"incomplete download: got {written} of {total} bytes")
    shutil.move(str(tmp), str(dest))
    return written


def looks_like_sigproc(path: Path) -> bool:
    with open(path, "rb") as fh:
        head = fh.read(16)
    return len(head) >= 16 and head[4:16] == b"HEADER_START"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", action="append", help="source URL (may repeat; tried in order)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"destination (default: {DEFAULT_OUT})")
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = ap.parse_args(argv)

    out: Path = args.out
    if out.exists() and not args.force:
        if looks_like_sigproc(out):
            print(f"[fetch] already present: {out} ({_human(out.stat().st_size).strip()})")
            return 0
        print(f"[fetch] {out} exists but is not a SIGPROC file; re-downloading")

    urls = args.url or list(DEFAULT_URLS)
    last_err: Exception | None = None
    for url in urls:
        print(f"[fetch] {url}\n     -> {out}")
        try:
            n = download(url, out)
        except (urllib.error.URLError, IOError, TimeoutError) as exc:
            print(f"[fetch] failed: {exc}")
            last_err = exc
            continue
        if not looks_like_sigproc(out):
            print("[fetch] downloaded file has no SIGPROC HEADER_START marker")
            last_err = ValueError("not a SIGPROC filterbank")
            continue
        print(f"[fetch] done: {_human(n).strip()}")
        return 0

    print(f"[fetch] all sources failed (last error: {last_err})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
