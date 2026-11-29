"""Step 1B Packager: Build compact C2-only archives (<= 7 MB per CBraMod chunk)
and 3-cell Colab A100 notebook (`EEG_Paper2_Phase4_C1_C2_Colab.ipynb`).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
from pathlib import Path


P4_CODE = Path(r"D:\EEG\code\paper2_dynamics\phase4")
P3_LOCK = Path(r"D:\EEG\code\paper2_dynamics\results\phase3\phase3_locked_config.json")
P4_RES = Path(r"D:\EEG\code\paper2_dynamics\results\phase4")
R2_RES = Path(r"D:\EEG\code\route2_generalization\results")
BUNDLE_DIR = P4_RES / "colab_bundle"
CHUNK_BYTES = 7 * 1024 * 1024  # 7.0 MiB -> 4 parts per 26.3 MB CBraMod checkpoint


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_c2_code_tar() -> Path:
    out_p = BUNDLE_DIR / "phase4_c2_code.tar.gz"
    with tarfile.open(out_p, "w:gz") as tf:
        for pyf in (
            "colab_phase4_utils.py",
            "colab_sequence_heads.py",
            "colab_backbones.py",
            "colab_run_c2_physionet2018_mgh.py",
        ):
            tf.add(P4_CODE / pyf, arcname=pyf)
        tf.add(P3_LOCK, arcname="phase3_locked_config.json")
        for fpath in sorted((P4_CODE / "cbramod").rglob("*")):
            if fpath.is_file() and "__pycache__" not in fpath.parts:
                rel = fpath.relative_to(P4_CODE)
                tf.add(fpath, arcname=str(rel).replace("\\", "/"))
    return out_p


def make_isruc_bb_tiny_tar() -> Path:
    out_p = BUNDLE_DIR / "isruc_bb_tiny_5fold.tar.gz"
    sub = "r2c_isruc_s1_tinysleepnet"
    with tarfile.open(out_p, "w:gz") as tf:
        for fold in range(5):
            pt = R2_RES / sub / f"fold{fold}_best.pt"
            assert pt.exists(), f"Missing {pt}"
            tf.add(pt, arcname=f"isruc_bb_ckpts/{sub}/fold{fold}_best.pt")
    return out_p


def make_cbramod_split_parts() -> tuple[Path, list[Path]]:
    parts_dir = BUNDLE_DIR / "isruc_bb_cbramod_parts"
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    src_dir = R2_RES / "r2c_isruc_s1_cbramod"
    sha_map: dict[str, str] = {}
    parts: list[Path] = []
    for fold in range(5):
        pt = src_dir / f"fold{fold}_best.pt"
        assert pt.exists(), f"Missing {pt}"
        sha_map[pt.name] = _sha256(pt)
        with pt.open("rb") as f:
            pi = 0
            while True:
                buf = f.read(CHUNK_BYTES)
                if not buf:
                    break
                p_out = parts_dir / f"{pt.name}.p{pi}"
                p_out.write_bytes(buf)
                parts.append(p_out)
                pi += 1
        assert pi == 4, f"Expected 4 parts for {pt.name}, got {pi}"
    manifest = parts_dir / "cb_sha256.json"
    manifest.write_text(json.dumps(sha_map, indent=2), encoding="utf-8")
    return manifest, parts


def make_c2_colab_notebook() -> Path:
    out_p = BUNDLE_DIR / "EEG_Paper2_Phase4_C1_C2_Colab.ipynb"

    def _cell(src: str):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in src.strip().splitlines()],
        }

    c1 = """
# Cell 1: Verify A100 GPU, install wfdb+h5py, mount Drive & unpack/reassemble C2 checkpoints
import hashlib, json, os, shutil, subprocess, torch
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
print("CPU cores:", os.cpu_count())
print(subprocess.check_output(["df", "-h", "/content"], text=True))

subprocess.check_call(["pip", "-q", "install", "wfdb", "h5py"])
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

DRIVE_DIR = "/content/drive/MyDrive/EEG_Paper2_Phase4"
WORK_DIR = "/content/work"
assert os.path.isdir(DRIVE_DIR), f"Missing Drive folder: {DRIVE_DIR}"
os.makedirs(WORK_DIR, exist_ok=True)
print("Drive contents:", sorted(os.listdir(DRIVE_DIR)))

for fname in ("phase4_c2_code.tar.gz", "isruc_bb_tiny_5fold.tar.gz", "isruc_phase4_ckpts.tar.gz"):
    src = os.path.join(DRIVE_DIR, fname)
    assert os.path.isfile(src), f"Missing {src}"
    dst = os.path.join(WORK_DIR, fname)
    shutil.copy2(src, dst)
    subprocess.check_call(["tar", "xzf", dst, "-C", WORK_DIR])

cb_src_dir = os.path.join(DRIVE_DIR, "isruc_bb_cbramod")
cb_dst_dir = os.path.join(WORK_DIR, "isruc_bb_ckpts", "r2c_isruc_s1_cbramod")
os.makedirs(cb_dst_dir, exist_ok=True)
with open(os.path.join(cb_src_dir, "cb_sha256.json"), "r", encoding="utf-8") as f:
    sha_map = json.load(f)

for fold in range(5):
    fname = f"fold{fold}_best.pt"
    out_pt = os.path.join(cb_dst_dir, fname)
    h = hashlib.sha256()
    with open(out_pt, "wb") as fout:
        for pi in range(4):
            part_p = os.path.join(cb_src_dir, f"{fname}.p{pi}")
            assert os.path.isfile(part_p), f"Missing part: {part_p}"
            data = open(part_p, "rb").read()
            fout.write(data)
            h.update(data)
    assert h.hexdigest() == sha_map[fname], f"SHA256 mismatch on {fname}!"
    print(f"Reassembled & verified {fname} ({os.path.getsize(out_pt)/(1024*1024):.2f} MB)")

bb_tiny = sorted(os.listdir(os.path.join(WORK_DIR, "isruc_bb_ckpts", "r2c_isruc_s1_tinysleepnet")))
bb_cb = sorted(os.listdir(cb_dst_dir))
fc_ck = sorted(os.listdir(os.path.join(WORK_DIR, "isruc_phase4_ckpts")))
print(f"Verified checkpoints: bb_tiny={len(bb_tiny)}, bb_cbramod={len(bb_cb)}, forecasters={len(fc_ck)}")
assert len(bb_tiny) == 5 and len(bb_cb) == 5 and len(fc_ck) == 10
print("Ready! /content/work:", sorted(os.listdir(WORK_DIR)))
"""

    c2 = """
# Cell 2: C2 1-Recording Live Schema & Unit Probe on PhysioNet 2018 (tr03-0005)
!python3 /content/work/colab_run_c2_physionet2018_mgh.py \\
  --work-dir /content/work \\
  --drive-dir /content/drive/MyDrive/EEG_Paper2_Phase4 \\
  --probe-only
"""

    c3 = """
# Cell 3: C2 Full 994-Patient PhysioNet 2018 MGH Zero-Shot Cross-Hospital + Real 3-15s AASM Micro-ACR
!OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 /content/work/colab_run_c2_physionet2018_mgh.py \\
  --work-dir /content/work \\
  --drive-dir /content/drive/MyDrive/EEG_Paper2_Phase4 \\
  --batch-size 20
"""

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": [_cell(c1), _cell(c2), _cell(c3)],
    }
    out_p.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return out_p


def main() -> None:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    p_code = make_c2_code_tar()
    print(f"Built {p_code.name}: {p_code.stat().st_size / 1024:.1f} KB")
    p_tiny = make_isruc_bb_tiny_tar()
    print(f"Built {p_tiny.name}: {p_tiny.stat().st_size / (1024*1024):.1f} MB")
    manifest, parts = make_cbramod_split_parts()
    max_mb = max(p.stat().st_size for p in parts) / (1024 * 1024)
    print(f"Built {len(parts)} CBraMod parts (max {max_mb:.2f} MB) + {manifest.name}")
    p_nb = make_c2_colab_notebook()
    print(f"Built {p_nb.name}: {p_nb.stat().st_size} B")


if __name__ == "__main__":
    main()
