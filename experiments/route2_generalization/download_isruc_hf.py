"""Fast parallel downloader & Zarr-v3 unpacker for HuggingFace `braindecode/isruc-sleep`
(All 110 ISRUC-Sleep recordings: 100 Subgroup-I clinical sleep-disorder patients + 10 Subgroup-III healthy controls,
6 standard EEG channels [C3-M2, C4-M1, F3-M2, F4-M1, O1-M2, O2-M1], 200 Hz, microvolts, 0.1 Hz HPF).

Zero dependency on zarr or braindecode: unpacks gzip-compressed little-endian float32 chunks directly into
fast mmap-friendly per-recording X.npy ([N, 6, 6000] float32) and y.npy ([N] int64).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm


HF_BASE = "https://huggingface.co/datasets/braindecode/isruc-sleep/resolve/main/sourcedata/braindecode/dataset.zarr/"
OUT_DIR = Path(r"D:\EEG\code\route2_generalization\assets\isruc_hf")
REC_DIR = OUT_DIR / "records"


def fetch_bytes(session: requests.Session, url: str, retries: int = 10, timeout: int = 90) -> bytes:
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                raise FileNotFoundError(url)
            time.sleep(min(2.0 * (attempt + 1), 15.0))
        except FileNotFoundError:
            raise
        except Exception:
            if attempt == retries - 1:
                raise
            # Recreate underlying connection cleanly on proxy resets
            session.close()
            time.sleep(min(2.5 * (attempt + 1), 20.0))
    raise RuntimeError(f"Failed to fetch {url}")


def download_one_recording(rec_idx: int) -> dict:
    rec_name = f"recording_{rec_idx}"
    out_sub = REC_DIR / rec_name
    meta_json_path = out_sub / "meta.json"
    if meta_json_path.exists() and (out_sub / "X.npy").exists() and (out_sub / "y.npy").exists():
        return json.loads(meta_json_path.read_text(encoding="utf-8"))

    out_sub.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    rec_url = HF_BASE + f"{rec_name}/"

    zmeta = json.loads(fetch_bytes(session, rec_url + "zarr.json"))
    dmeta = json.loads(fetch_bytes(session, rec_url + "data/zarr.json"))
    tsv_text = fetch_bytes(session, rec_url + "metadata.tsv").decode("utf-8")

    desc = zmeta.get("attributes", {}).get("description", {})
    subject = str(desc.get("subject", f"UNK_{rec_idx}"))
    subgroup = "S1" if subject.startswith("I") and not subject.startswith("III") else ("S3" if subject.startswith("III") else "OTHER")

    shape = dmeta["shape"]  # [N, 6, 6000]
    chunk_shape = dmeta["chunk_grid"]["configuration"]["chunk_shape"]  # [C0, 6, 6000]
    n_epochs, n_ch, n_t = int(shape[0]), int(shape[1]), int(shape[2])
    c0 = int(chunk_shape[0])
    n_chunks = math.ceil(n_epochs / c0)

    # Parse metadata.tsv targets
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
    rows = list(reader)
    assert len(rows) == n_epochs, f"{rec_name}: meta rows {len(rows)} != shape {n_epochs}"
    y = np.array([int(r["target"]) for r in rows], dtype=np.int64)
    i_start = np.array([int(r["i_start_in_trial"]) for r in rows], dtype=np.int64)

    # Download & unpack all chunks in order
    X = np.empty((n_epochs, n_ch, n_t), dtype=np.float32)
    for ci in range(n_chunks):
        raw_gz = fetch_bytes(session, rec_url + f"data/c/{ci}/0/0", timeout=90)
        buf = gzip.decompress(raw_gz)
        arr = np.frombuffer(buf, dtype="<f4").reshape(c0, n_ch, n_t)
        s0 = ci * c0
        s1 = min(n_epochs, s0 + c0)
        X[s0:s1] = arr[: s1 - s0]

    assert np.isfinite(X).all(), f"{rec_name} contains non-finite values!"
    np.save(out_sub / "X.npy", X)
    np.save(out_sub / "y.npy", y)
    np.save(out_sub / "i_start.npy", i_start)

    uniq, cnts = np.unique(y, return_counts=True)
    info = dict(
        rec_idx=rec_idx,
        rec_name=rec_name,
        subject=subject,
        subgroup=subgroup,
        n_epochs=n_epochs,
        n_ch=n_ch,
        n_t=n_t,
        sfreq=200,
        unit="uV",
        channels=["C3-M2", "C4-M1", "F3-M2", "F4-M1", "O1-M2", "O2-M1"],
        label_counts={str(int(k)): int(v) for k, v in zip(uniq, cnts)},
    )
    meta_json_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    t0 = time.monotonic()
    REC_DIR.mkdir(parents=True, exist_ok=True)
    zroot = requests.get(HF_BASE + "zarr.json", timeout=30).json()
    n_ds = int(zroot["attributes"]["n_datasets"])
    print(f"[ISRUC-HF] Downloading & unpacking {n_ds} clinical recordings from braindecode/isruc-sleep...", flush=True)

    # Verify recording_0 first sequentially to inspect exact labels
    info0 = download_one_recording(0)
    print(f"  [Probe rec0] subject={info0['subject']} ({info0['subgroup']}), n_ep={info0['n_epochs']}, labels={info0['label_counts']}", flush=True)

    results = [info0]
    failed: list[int] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_one_recording, idx): idx for idx in range(1, n_ds)}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="ISRUC-HF 110 recs"):
            idx = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                print(f"\n[WARN] rec {idx} failed ({exc}); queued for retry.", flush=True)
                failed.append(idx)
    for idx in failed:
        results.append(download_one_recording(idx))

    results.sort(key=lambda d: d["rec_idx"])
    s1 = [r for r in results if r["subgroup"] == "S1"]
    s3 = [r for r in results if r["subgroup"] == "S3"]
    manifest = dict(
        source="huggingface:braindecode/isruc-sleep",
        n_recordings=len(results),
        n_s1=len(s1),
        n_s3=len(s3),
        total_epochs=sum(r["n_epochs"] for r in results),
        s1_epochs=sum(r["n_epochs"] for r in s1),
        s3_epochs=sum(r["n_epochs"] for r in s3),
        elapsed_seconds=round(time.monotonic() - t0, 1),
        recordings=results,
    )
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[DONE] ISRUC-HF ready in {manifest['elapsed_seconds']}s: "
        f"S1={len(s1)} patients ({manifest['s1_epochs']:,} ep), "
        f"S3={len(s3)} subjects ({manifest['s3_epochs']:,} ep) -> {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
