"""Download the datasheet PDFs referenced by footprint_params.jsonl.

Polite by design: one request at a time, a pause between requests to the same
host, a size cap, and resumable (URLs already in the manifest are skipped).
Only real PDFs (checked by their first bytes) are saved; HTML landing pages
and errors are recorded in the manifest so they can be reviewed or fixed.

Usage:
    python -m data_pipeline.download_datasheets --limit 20      # try a few first
    python -m data_pipeline.download_datasheets                  # everything

Files land in data/raw/datasheets/<sha256-of-url>.pdf; the manifest is
data/raw/datasheets/manifest.jsonl. Datasheets are the manufacturers'
copyright: they stay local and are never committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

USER_AGENT = "pcb-ai-dataset-builder/0.1 (research; contact via repository)"
MAX_BYTES = 40 * 1024 * 1024
TIMEOUT_S = 30
PER_HOST_DELAY_S = 2.0


def url_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]


def load_manifest(path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    entry = json.loads(line)
                    done[entry["url"]] = entry
    return done


def wanted_urls(params_path: Path) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    with params_path.open(encoding="utf-8") as fh:
        for line in fh:
            for url in json.loads(line)["datasheet_urls"]:
                if url not in seen:
                    seen.add(url)
                    urls.append(url)
    return urls


def fetch(session: requests.Session, url: str, dest: Path) -> dict:
    """Download one URL; return a manifest entry."""
    entry: dict = {"url": url, "key": url_key(url)}
    try:
        with session.get(url, timeout=TIMEOUT_S, stream=True, allow_redirects=True) as resp:
            entry["http_status"] = resp.status_code
            entry["final_url"] = resp.url
            entry["content_type"] = resp.headers.get("Content-Type", "")
            if resp.status_code != 200:
                entry["status"] = "http_error"
                return entry
            chunks: list[bytes] = []
            size = 0
            for chunk in resp.iter_content(64 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    entry["status"] = "too_large"
                    return entry
                chunks.append(chunk)
    except requests.RequestException as exc:
        entry["status"] = "network_error"
        entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
        return entry

    data = b"".join(chunks)
    if not data.lstrip()[:5].startswith(b"%PDF-"):
        entry["status"] = "not_pdf"
        return entry

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    entry.update(status="ok", file=dest.name, bytes=len(data),
                 sha256=hashlib.sha256(data).hexdigest())
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, default=Path("data/processed/footprint_params.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/datasheets"))
    parser.add_argument("--limit", type=int, default=0, help="stop after N new downloads attempts")
    parser.add_argument("--retry-failed", action="store_true",
                        help="retry URLs whose earlier attempt did not succeed")
    args = parser.parse_args(argv)

    manifest_path = args.out_dir / "manifest.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done = load_manifest(manifest_path)

    todo = [u for u in wanted_urls(args.params)
            if u not in done or (args.retry_failed and done[u].get("status") != "ok")]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(done)} already in manifest, {len(todo)} to fetch")

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    last_hit: dict[str, float] = {}
    counts: dict[str, int] = {}

    with manifest_path.open("a", encoding="utf-8") as manifest:
        for i, url in enumerate(todo, 1):
            host = urlparse(url).netloc
            wait = PER_HOST_DELAY_S - (time.monotonic() - last_hit.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            entry = fetch(session, url, args.out_dir / f"{url_key(url)}.pdf")
            last_hit[host] = time.monotonic()
            entry["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            manifest.write(json.dumps(entry) + "\n")
            manifest.flush()
            counts[entry["status"]] = counts.get(entry["status"], 0) + 1
            print(f"[{i}/{len(todo)}] {entry['status']:<13} {url}", file=sys.stderr)

    print("summary:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "nothing to do")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
