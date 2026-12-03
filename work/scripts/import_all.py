"""Import all bench ZIPs into their workspaces via the intake preview/commit API."""
import json
import sys
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:20648"


def post_file(url, path, extra=None):
    boundary = "----benchintake"
    data = Path(path).read_bytes()
    parts = []
    if extra:
        for k, v in extra.items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="bundle"; filename="{Path(path).name}"\r\n'
        f"Content-Type: application/zip\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)


def intake(ws, path):
    prev = post_file(f"{BASE}/api/workspaces/{ws}/intake/preview", path)
    done = post_file(f"{BASE}/api/workspaces/{ws}/intake/commit", path, {"checksum": prev["checksum"]})
    return prev, done


def main():
    planning = Path("/workspace/work/planning_ws.txt").read_text().strip()
    r1 = Path("/workspace/work/r1_ws.txt").read_text().strip()
    r2 = Path("/workspace/work/r2_ws.txt").read_text().strip()

    for z in sorted(Path("/workspace/work/data/planning/reference").glob("*.zip")):
        prev, done = intake(planning, z)
        print(f"planning <- {z.name}: {len(done['captures'])} captures (repeat={done['previously_imported']})")
    for z in sorted(Path("/workspace/work/data/r1").glob("*.zip")):
        prev, done = intake(r1, z)
        print(f"r1 <- {z.name}: {len(done['captures'])} captures (repeat={done['previously_imported']})")
    for z in sorted(Path("/workspace/work/data/r2").glob("*.zip")):
        prev, done = intake(r2, z)
        print(f"r2 <- {z.name}: {len(done['captures'])} captures (repeat={done['previously_imported']})")


if __name__ == "__main__":
    main()
