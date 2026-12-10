"""Download CC3M (pixparse/cc3m-wds) train shards with resume and sha256 check."""
import argparse
import hashlib
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "pixparse/cc3m-wds"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def manifest(out):
    """File list pinned to one dataset revision, saved so later runs reuse it."""
    path = out / "manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    url = f"https://huggingface.co/api/datasets/{REPO}?blobs=true"
    info = json.load(urllib.request.urlopen(url, timeout=60))
    files = [
        {"name": s["rfilename"], "size": s["size"], "sha256": s["lfs"]["sha256"]}
        for s in info["siblings"]
        if s["rfilename"].startswith("cc3m-train-") and s["rfilename"].endswith(".tar")
    ]
    m = {"revision": info["sha"], "files": sorted(files, key=lambda x: x["name"])}
    path.write_text(json.dumps(m, indent=1))
    return m


def fetch(item, revision, out):
    final = out / item["name"]
    if final.exists() and final.stat().st_size == item["size"]:
        return item["name"], "present"
    part = out / (item["name"] + ".part")
    for attempt in range(8):
        subprocess.run(
            ["curl", "-sSfL", "-C", "-", "--connect-timeout", "30",
             "--speed-time", "60", "--speed-limit", "10000",
             "-o", str(part), f"{BASE}/{revision}/{item['name']}"],
            check=False,
        )
        if part.exists() and part.stat().st_size >= item["size"]:
            if part.stat().st_size == item["size"] and sha256(part) == item["sha256"]:
                part.rename(final)
                return item["name"], "ok"
            part.unlink()  # corrupted: start this shard again
        time.sleep(10 * (attempt + 1))
    return item["name"], "FAILED"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--limit", type=int, default=0, help="only the first N shards")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    m = manifest(a.out)
    files = m["files"][: a.limit] if a.limit else m["files"]
    start = time.time()
    done_bytes, failed = 0, []
    with ThreadPoolExecutor(a.jobs) as pool:
        for i, (name, status) in enumerate(
            pool.map(lambda x: fetch(x, m["revision"], a.out), files), 1
        ):
            if status == "ok":
                done_bytes += next(f["size"] for f in files if f["name"] == name)
            if status == "FAILED":
                failed.append(name)
            rate = done_bytes / max(time.time() - start, 1) / 1e6
            print(f"{i}/{len(files)} {name} {status} avg {rate:.1f} MB/s", flush=True)
    print(f"finished; failed shards: {failed}", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
