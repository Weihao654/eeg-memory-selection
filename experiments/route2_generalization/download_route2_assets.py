"""Download open, approval-free Route 2 assets:
1. CBraMod (ICLR 2025, 9,000+ h TUEG pretrained) official model code + pretrained_weights.pth (~19 MB).
2. ISRUC-Sleep Subgroup 1 (100 clinical sleep-disorder patients) from official ISRUC server
   (ExtractedChannels/subgroupI-mat + subgroupI labels/archives).
3. Sleep-EDF Telemetry (ST, 22 insomnia/medication subjects, 44 nights) from PhysioNet (~500 MB)
   for zero-shot cross-population clinical evaluation.
"""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm


ASSET_ROOT = Path(r"D:\EEG\code\route2_generalization\assets")
CBRAMOD_DIR = ASSET_ROOT / "cbramod"
ISRUC_DIR = ASSET_ROOT / "isruc_s1"
ST_DIR = ASSET_ROOT / "sleepedf_st"


def download_file(url: str, dst: Path, timeout: int = 60, show_bar: bool = True) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return True
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        r = requests.get(url, stream=True, timeout=timeout, allow_redirects=True)
        if r.status_code != 200:
            print(f"[WARN] HTTP {r.status_code}: {url}", flush=True)
            return False
        total = int(r.headers.get("content-length", 0))
        with tmp.open("wb") as f:
            if show_bar and total > 100_000:
                with tqdm(total=total, unit="B", unit_scale=True, desc=dst.name) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
                            bar.update(len(chunk))
            else:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if chunk:
                        f.write(chunk)
        tmp.replace(dst)
        return True
    except Exception as exc:
        print(f"[ERR] {url} -> {exc}", flush=True)
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False


def fetch_cbramod() -> None:
    print("\n=== 1. Downloading CBraMod (ICLR 2025) official model code + pretrained_weights.pth ===", flush=True)
    files = {
        "models/cbramod.py": "https://raw.githubusercontent.com/wjq-learning/CBraMod/main/models/cbramod.py",
        "models/criss_cross_transformer.py": "https://raw.githubusercontent.com/wjq-learning/CBraMod/main/models/criss_cross_transformer.py",
        "models/model_for_isruc.py": "https://raw.githubusercontent.com/wjq-learning/CBraMod/main/models/model_for_isruc.py",
        "preprocessing/preprocessing_isruc.py": "https://raw.githubusercontent.com/wjq-learning/CBraMod/main/preprocessing/preprocessing_isruc.py",
        "pretrained_weights.pth": "https://huggingface.co/weighting666/CBraMod/resolve/main/pretrained_weights.pth",
    }
    for rel, url in files.items():
        ok = download_file(url, CBRAMOD_DIR / rel, timeout=120, show_bar=True)
        print(f"  [{'OK' if ok else 'FAIL'}] {rel} ({(CBRAMOD_DIR / rel).stat().st_size if ok else 0:,} B)", flush=True)


def fetch_sleepedf_st() -> None:
    print("\n=== 2. Downloading Sleep-EDF Telemetry (ST, 22 mild-insomnia/medication subjects, 44 nights) ===", flush=True)
    base = "https://physionet.org/files/sleep-edfx/1.0.0/sleep-telemetry/"
    r = requests.get(base, timeout=30)
    r.raise_for_status()
    edfs = sorted(set(re.findall(r'href="(ST[0-9A-Za-z_-]+\.edf)"', r.text)))
    print(f"  Found {len(edfs)} EDF files on PhysioNet sleep-telemetry.", flush=True)

    def _get(fname: str) -> tuple[str, bool]:
        return fname, download_file(base + fname, ST_DIR / fname, timeout=90, show_bar=False)

    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_get, f) for f in edfs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Sleep-EDF ST"):
            _, ok = fut.result()
            ok_cnt += int(ok)
    print(f"  [DONE] Sleep-EDF ST: {ok_cnt}/{len(edfs)} files ready in {ST_DIR}", flush=True)


def fetch_isruc_s1(max_subjects: int = 100) -> None:
    print(f"\n=== 3. Downloading ISRUC-Sleep Subgroup 1 ({max_subjects} clinical sleep-disorder patients) ===", flush=True)
    mat_base = "http://dataset.isr.uc.pt/ISRUC_Sleep/ExtractedChannels/subgroupI-mat/"
    raw_base = "http://dataset.isr.uc.pt/ISRUC_Sleep/subgroupI/"

    # Probe subject1.mat and check directory listing of subgroupI for label files
    probe_mat = download_file(mat_base + "subject1.mat", ISRUC_DIR / "mat" / "subject1.mat", timeout=60, show_bar=True)
    if not probe_mat:
        print("[WARN] ISRUC official mat server unreachable or timed out.", flush=True)
        return

    # Check whether subject1.mat contains labels or if we also need 1.rar / label txt
    import scipy.io
    m1 = scipy.io.loadmat(str(ISRUC_DIR / "mat" / "subject1.mat"))
    keys = [k for k in m1.keys() if not k.startswith("__")]
    print(f"  subject1.mat keys: {keys}", flush=True)

    def _get_mat(i: int) -> tuple[int, bool]:
        return i, download_file(mat_base + f"subject{i}.mat", ISRUC_DIR / "mat" / f"subject{i}.mat", timeout=120, show_bar=False)

    ok_mat = 1
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_get_mat, i) for i in range(2, max_subjects + 1)]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="ISRUC-S1 .mat"):
            _, ok = fut.result()
            ok_mat += int(ok)
    print(f"  [MAT] Downloaded {ok_mat}/{max_subjects} subject .mat files.", flush=True)

    # Also check if label txts exist directly or in subgroupI/{i}.rar
    r_chk = requests.head(raw_base + "1/1_1.txt", timeout=20)
    print(f"  Probe raw label 1/1_1.txt -> HTTP {r_chk.status_code}", flush=True)
    r_rar = requests.head(raw_base + "1.rar", timeout=20)
    print(f"  Probe raw archive 1.rar -> HTTP {r_rar.status_code} (len={r_rar.headers.get('content-length')})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cbramod", action="store_true")
    ap.add_argument("--st", action="store_true")
    ap.add_argument("--isruc", action="store_true")
    ap.add_argument("--isruc-max", type=int, default=100)
    args = ap.parse_args()
    if not (args.cbramod or args.st or args.isruc):
        args.cbramod = args.st = args.isruc = True
    if args.cbramod:
        fetch_cbramod()
    if args.st:
        fetch_sleepedf_st()
    if args.isruc:
        fetch_isruc_s1(args.isruc_max)


if __name__ == "__main__":
    main()
