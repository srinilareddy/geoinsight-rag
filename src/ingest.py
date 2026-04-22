import re
import json
import hashlib
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from src.sources import SOURCES

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

def safe_name(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s).strip("_")

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def download(url: str, out: Path) -> None:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    out.write_bytes(r.content)

def scrape_html(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; GeoInsight/1.0)"}
    r = requests.get(url, timeout=120, headers=headers)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")
    text = soup.get_text(separator="\n")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)

def main():
    manifest = []
    for src in SOURCES:
        name = safe_name(src["name"])
        try:
            if src["type"] == "pdf":
                out = RAW_DIR / f"{name}.pdf"
                if not out.exists():
                    print("Downloading PDF:", src["url"])
                    download(src["url"], out)
                manifest.append({
                    "name": name,
                    "type": "pdf",
                    "path": str(out),
                    "url": src["url"],
                    "hash": sha256_file(out),
                    "tags": src.get("tags", {}),
                })

            elif src["type"] == "html":
                out = RAW_DIR / f"{name}.txt"
                if not out.exists():
                    print("Scraping HTML:", src["url"])
                    out.write_text(scrape_html(src["url"]), encoding="utf-8")
                manifest.append({
                    "name": name,
                    "type": "html",
                    "path": str(out),
                    "url": src["url"],
                    "hash": sha256_file(out),
                    "tags": src.get("tags", {}),
                })

        except Exception as e:
            print(f"  ⚠ Skipping {src['name']}: {e}")
            continue

    Path("data").mkdir(exist_ok=True)
    Path("data/manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved manifest ({len(manifest)} docs) -> data/manifest.json")

if __name__ == "__main__":
    main()