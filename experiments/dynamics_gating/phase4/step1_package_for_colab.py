"""Step 1 Packager: Bundle Phase 4 + C1 + C2 code, locked config, ISRUC backbones,
5-fold caches, and a turnkey 4-cell Colab A100 notebook (`EEG_Paper2_Phase4_C1_C2_Colab.ipynb`).
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path


P4_CODE = Path(r"D:\EEG\code\paper2_dynamics\phase4")
P3_LOCK = Path(r"D:\EEG\code\paper2_dynamics\results\phase3\phase3_locked_config.json")
P4_RES = Path(r"D:\EEG\code\paper2_dynamics\results\phase4")
R2_RES = Path(r"D:\EEG\code\route2_generalization\results")
BUNDLE_DIR = P4_RES / "colab_bundle"


def make_code_and_ckpts_tar() -> Path:
    out_p = BUNDLE_DIR / "phase4_code_and_isruc_ckpts.tar.gz"
    with tarfile.open(out_p, "w:gz") as tf:
        for pyf in (
            "colab_phase4_utils.py",
            "colab_sequence_heads.py",
            "colab_backbones.py",
            "colab_run_phase4_and_c1.py",
            "colab_run_c2_physionet2018_mgh.py",
        ):
            tf.add(P4_CODE / pyf, arcname=pyf)
        tf.add(P3_LOCK, arcname="phase3_locked_config.json")
        for fpath in sorted((P4_CODE / "cbramod").rglob("*")):
            if fpath.is_file() and "__pycache__" not in fpath.parts:
                rel = fpath.relative_to(P4_CODE)
                tf.add(fpath, arcname=str(rel).replace("\\", "/"))
        for sub in ("r2c_isruc_s1_tinysleepnet", "r2c_isruc_s1_cbramod"):
            for fold in range(5):
                pt = R2_RES / sub / f"fold{fold}_best.pt"
                assert pt.exists(), f"Missing {pt}"
                tf.add(pt, arcname=f"isruc_bb_ckpts/{sub}/fold{fold}_best.pt")
    return out_p


def make_caches_tar() -> Path:
    out_p = BUNDLE_DIR / "phase4_5fold_caches.tar"
    caches_dir = P4_RES / "caches"
    manifest = P4_RES / "phase4_cache_manifest.json"
    assert manifest.exists(), "Run step0_extract_all_5fold_caches.py first!"
    with tarfile.open(out_p, "w") as tf:
        tf.add(manifest, arcname="phase4_cache_manifest.json")
        for npz in sorted(caches_dir.glob("*.npz")):
            tf.add(npz, arcname=f"caches/{npz.name}")
    return out_p


def make_colab_notebook() -> Path:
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
# Cell 1: Verify A100 / PRO 6000 GPU, install wfdb+h5py, mount Drive & unpack to local NVMe SSD
import os, shutil, subprocess, torch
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

for fname, flags in (
    ("phase4_code_and_isruc_ckpts.tar.gz", "xzf"),
    ("phase4_5fold_caches.tar", "xf"),
):
    src = os.path.join(DRIVE_DIR, fname)
    dst = os.path.join(WORK_DIR, fname)
    if not os.path.exists(dst):
        print(f"Copying {fname} to local SSD...")
        shutil.copy2(src, dst)
    print(f"Extracting {fname}...")
    subprocess.check_call(["tar", flags, dst, "-C", WORK_DIR])

print("Ready! Local /content/work:", sorted(os.listdir(WORK_DIR)))
"""

    c2 = """
# Cell 2: Phase 4 One-Shot Sealed 5-Fold + Zero-Shot ST + Colab C1 (3-Seed & 4-Architecture Benchmarks)
!OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 /content/work/colab_run_phase4_and_c1.py \\
  --work-dir /content/work \\
  --drive-dir /content/drive/MyDrive/EEG_Paper2_Phase4 \\
  --workers 3
"""

    c3 = """
# Cell 3: C2 1-Recording Live Schema & Unit Probe on PhysioNet 2018 (tr03-0005)
!python3 /content/work/colab_run_c2_physionet2018_mgh.py \\
  --work-dir /content/work \\
  --drive-dir /content/drive/MyDrive/EEG_Paper2_Phase4 \\
  --probe-only
"""

    c4 = """
# Cell 4: C2 Full 994-Patient PhysioNet 2018 MGH Zero-Shot Cross-Hospital + Real AASM Micro-ACR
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
        "cells": [_cell(c1), _cell(c2), _cell(c3), _cell(c4)],
    }
    out_p.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return out_p


def main() -> None:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    p_code = make_code_and_ckpts_tar()
    print(f"Built {p_code.name}: {p_code.stat().st_size / (1024*1024):.1f} MB")
    p_cache = make_caches_tar()
    print(f"Built {p_cache.name}: {p_cache.stat().st_size / (1024*1024):.1f} MB")
    p_nb = make_colab_notebook()
    print(f"Built {p_nb.name}: {p_nb.stat().st_size} B")


if __name__ == "__main__":
    main()
