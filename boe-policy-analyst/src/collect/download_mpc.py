#!/usr/bin/env python3
"""Download official Bank of England MPC summary and minutes documents."""

from __future__ import annotations

import argparse
import html
import json
import re
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import certifi

PUBLICATIONS = (
    {
        "key": "2023-06",
        "publication_date": "2023-06-22",
        "period": "June 2023 — tightening period",
        "page_url": "https://www.bankofengland.co.uk/monetary-policy-summary-and-minutes/2023/june-2023",
        "filename": "mpc_2023_06.pdf",
        "pdf_url": "https://www.bankofengland.co.uk/-/media/boe/files/monetary-policy-summary-and-minutes/2023/monetary-policy-summary-and-minutes-june-2023.pdf",
    },
    {
        "key": "2019-06",
        "publication_date": "2019-06-20",
        "period": "June 2019 — relatively stable policy",
        "page_url": "https://www.bankofengland.co.uk/monetary-policy-summary-and-minutes/2019/june-2019",
        "filename": "mpc_2019_06.pdf",
        "pdf_url": "https://www.bankofengland.co.uk/-/media/boe/files/monetary-policy-summary-and-minutes/2019/june-2019.pdf",
    },
    {
        "key": "2024-08",
        "publication_date": "2024-08-01",
        "period": "August 2024 — easing period",
        "page_url": "https://www.bankofengland.co.uk/monetary-policy-summary-and-minutes/2024/august-2024",
        "filename": "mpc_2024_08.pdf",
        "pdf_url": "https://www.bankofengland.co.uk/-/media/boe/files/monetary-policy-summary-and-minutes/2024/monetary-policy-summary-and-minutes-august-2024.pdf",
    },
)

PDF_MAGIC = b"%PDF-"
USER_AGENT = "BoE-MPC-Collector/1.0 (+local research archive)"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} for {url}")
        return response.read()


def discover_pdf_url(page_url: str) -> str | None:
    page_html = fetch(page_url)
    text = page_html.decode("utf-8", errors="replace")

    for match in re.findall(r'(?i)href=["\']([^"\']+\.pdf[^"\']*)["\']', text):
        href = html.unescape(match)
        absolute = urllib.parse.urljoin(page_url, href)
        parsed = urllib.parse.urlparse(absolute)
        if parsed.scheme == "https" and parsed.netloc.endswith("bankofengland.co.uk"):
            if "monetary-policy-summary-and-minutes" in absolute.lower():
                return absolute

    return None


def is_genuine_pdf(data: bytes) -> bool:
    return data.startswith(PDF_MAGIC) and b"%%EOF" in data[-2048:]


def is_genuine_html(data: bytes) -> bool:
    text = data.decode("utf-8", errors="replace").lstrip().lower()
    return ("<!doctype html" in text or "<html" in text) and "monetary policy" in text


def download(publication: dict[str, str], boe_dir: Path) -> dict[str, object]:
    page_url = publication["page_url"]
    filename = publication["filename"]
    output = boe_dir / filename

    entry: dict[str, object] = {
        "key": publication["key"],
        "publication_date": publication["publication_date"],
        "period": publication["period"],
        "source_url": page_url,
        "pdf_url": publication.get("pdf_url"),
        "local_filename": filename,
        "status": "not_downloaded",
    }

    if output.exists():
        data = output.read_bytes()
        if is_genuine_pdf(data):
            entry["status"] = "already_present_valid_pdf"
            entry["pdf_url"] = publication.get("pdf_url")
            return entry
        if is_genuine_html(data):
            entry["status"] = "already_present_valid_html"
            entry["pdf_url"] = None
            return entry
        entry["status"] = "existing_file_failed_validation"
        entry["error"] = "Existing file is neither a genuine PDF nor HTML"
        return entry

    try:
        pdf_url = discover_pdf_url(page_url)
        entry["pdf_url"] = pdf_url

        if pdf_url:
            data = fetch(pdf_url)
            if not is_genuine_pdf(data):
                raise RuntimeError("Downloaded PDF failed PDF magic or EOF validation")
            output.write_bytes(data)
            entry["status"] = "downloaded_pdf"
            entry["bytes"] = len(data)
            return entry

        page_data = fetch(page_url)
        if not is_genuine_html(page_data):
            raise RuntimeError("Official page did not contain genuine MPC HTML")
        html_output = output.with_suffix(".html")
        html_output.write_bytes(page_data)
        entry["local_filename"] = html_output.name
        entry["status"] = "downloaded_html_fallback"
        entry["bytes"] = len(page_data)
        return entry

    except (urllib.error.URLError, urllib.error.HTTPError, ssl.SSLError, TimeoutError, RuntimeError) as exc:
        entry["status"] = "failed"
        entry["error"] = str(exc)
        return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "raw" / "boe",
        help="Destination directory (default: data/raw/boe)",
    )
    args = parser.parse_args()

    boe_dir = args.output_dir.resolve()
    boe_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for publication in PUBLICATIONS:
        entry = download(publication, boe_dir)
        manifest.append(entry)
        print(f"{entry['key']}: {entry['status']} ({entry['local_filename']})")

    manifest_path = boe_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Manifest written to {manifest_path}")
    return 0 if all(entry["status"] not in {"failed", "existing_file_failed_validation"} for entry in manifest) else 1


if __name__ == "__main__":
    sys.exit(main())
