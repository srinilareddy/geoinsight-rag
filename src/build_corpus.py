import json
from pathlib import Path
from src.chunk import build_chunks

def main():
    manifest = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))
    all_chunks = []
    for item in manifest:
        chunks = build_chunks(item, chunk_size=1200, overlap=200)
        all_chunks.extend(chunks)
        print(f"{item['name']}: {len(chunks)} chunks")

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/processed/chunks.json").write_text(json.dumps(all_chunks, indent=2), encoding="utf-8")
    print(f"\nTotal chunks: {len(all_chunks)} -> data/processed/chunks.json")

if __name__ == "__main__":
    main()
