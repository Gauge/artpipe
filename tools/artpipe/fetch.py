"""Fetch only the exact public weights in the lock, into this installation."""

import argparse
import concurrent.futures
import hashlib
import os
import time

import requests
from paths import code_root as ROOT, runtime_home, runtime_path



def download(row):
    if runtime_home != ROOT:
        raise ValueError("Install weights from the runtime checkout")
    dest = runtime_path(row["path"])
    if not dest.is_relative_to(ROOT) or not row["url"].startswith(
        "https://huggingface.co/"
    ):
        raise ValueError(row["path"])
    dest.parent.mkdir(exist_ok=True, parents=True)
    from owned_paths import destination
    part = destination(ROOT, dest.with_suffix(dest.suffix + ".partial").relative_to(ROOT))
    if dest.exists():
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"]:
                return
        raise ValueError(f"Existing file differs, preserved {dest}")
    for i in range(5):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset < row["bytes"]:
                url = row["url"] + "?download=true"
                with requests.get(
                    url,
                    stream=True,
                    timeout=(20, 90),
                    headers={"Range": f"bytes={offset}-"} if offset else {},
                ) as r:
                    r.raise_for_status()
                    if r.status_code == 206 and not r.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {offset}-"):
                        raise ValueError("unexpected byte range")
                    with part.open("ab" if r.status_code == 206 else "wb") as out:
                        for b in r.iter_content(1024**2):
                            out.write(b)
            if part.stat().st_size != row["bytes"]:
                raise IOError("incomplete download")
            with part.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if row["sha256"] != actual:
                raise ValueError("Digest mismatch " + str(dest))
            os.replace(part, dest)
            print("verified", dest.name, flush=True)
            return
        except (requests.RequestException, OSError) as e:
            print(
                "retry",
                i + 1,
                dest.name,
                type(e).__name__,
                getattr(getattr(e, "response", None), "status_code", None),
                flush=True,
            )
            time.sleep(2**i)
    raise IOError("download failed: " + dest.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="*")
    args = ap.parse_args()
    from model_records import lock_rows
    assets = lock_rows("workflows/artpipe/weights.lock.json")
    if set(args.groups) - {a["group"] for a in assets}:
        ap.error("unknown group")
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                download,
                [a for a in assets if not args.groups or a["group"] in args.groups],
            )
        )
