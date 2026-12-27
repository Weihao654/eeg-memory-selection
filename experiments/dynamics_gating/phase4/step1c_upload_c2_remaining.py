"""Step 1C Uploader: Upload cb_sha256.json + 20 split CBraMod parts (<= 7.0 MB each)
using 2 parallel workers into `isruc_bb_cbramod` (`EEG_DRIVE_CB_FOLDER_ID`),
then wait (if needed) for all 10 `isruc_phase4_ckpts/*.pt`, tar them into
`isruc_phase4_ckpts.tar.gz`, and upload to `EEG_DRIVE_ROOT_ID`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path


DRIVE_ROOT_ID = os.environ.get("EEG_DRIVE_ROOT_ID", "<YOUR_DRIVE_ROOT_FOLDER_ID>")
CB_FOLDER_ID = os.environ.get("EEG_DRIVE_CB_FOLDER_ID", "<YOUR_DRIVE_CBRAMOD_FOLDER_ID>")
BUNDLE_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\colab_bundle")
PARTS_DIR = BUNDLE_DIR / "isruc_bb_cbramod_parts"
FC_CKPT_DIR = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\outputs_local\isruc_phase4_ckpts")


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def _list_names(folder_id: str) -> set[str]:
    cp = _run(["gdrive", "readonly", "ls", folder_id, "--json"])
    if cp.returncode == 0 and cp.stdout.strip():
        try:
            items = json.loads(cp.stdout)
            return {it.get("name", "") for it in items if isinstance(it, dict)}
        except Exception:
            pass
    cp2 = _run(["gdrive", "readonly", "ls", folder_id])
    return {line.split()[1] for line in cp2.stdout.splitlines()[2:] if len(line.split()) >= 2}


def _upload_with_retry(src: Path, parent_id: str, max_attempts: int = 3) -> str:
    for attempt in range(1, max_attempts + 1):
        t0 = time.monotonic()
        sz_mb = src.stat().st_size / (1024 * 1024)
        print(f"Uploading {src.name} ({sz_mb:.2f} MB), attempt {attempt}/{max_attempts}...", flush=True)
        cp = _run(["gdrive", "mutate", "upload", str(src), "--parent", parent_id])
        if cp.returncode == 0:
            msg = f"OK {src.name} ({time.monotonic()-t0:.1f}s): {cp.stdout.strip()}"
            print(f"  {msg}", flush=True)
            return msg
        print(f"  FAIL {src.name} rc={cp.returncode} ({time.monotonic()-t0:.1f}s): {cp.stderr.strip() or cp.stdout.strip()}", flush=True)
        time.sleep(3)
    raise RuntimeError(f"Failed uploading {src} after {max_attempts} attempts")


def main() -> None:
    existing_cb = _list_names(CB_FOLDER_ID)
    files_cb = [PARTS_DIR / "cb_sha256.json"] + [
        PARTS_DIR / f"fold{f}_best.pt.p{pi}" for f in range(5) for pi in range(4)
    ]
    todo_cb = [p for p in files_cb if p.name not in existing_cb]
    print(f"CBraMod parts already on Drive: {len(files_cb) - len(todo_cb)}/{len(files_cb)} | To upload: {len(todo_cb)}", flush=True)

    if todo_cb:
        with ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(lambda p: _upload_with_retry(p, CB_FOLDER_ID, max_attempts=3), todo_cb))

    expected_fc = [
        f"{tk}_f{f}_T3_Bal32_Gated.pt"
        for tk in ("isruc_tiny", "isruc_cbramod")
        for f in range(5)
    ]
    t_wait = time.monotonic()
    while True:
        ready = [FC_CKPT_DIR / name for name in expected_fc if (FC_CKPT_DIR / name).exists()]
        if len(ready) == 10:
            break
        if time.monotonic() - t_wait > 900:
            raise TimeoutError(f"Timed out waiting for all 10 forecaster ckpts (found {len(ready)}/10)")
        print(f"Waiting for forecaster checkpoints ({len(ready)}/10 ready)...", flush=True)
        time.sleep(15)

    tar_p = BUNDLE_DIR / "isruc_phase4_ckpts.tar.gz"
    with tarfile.open(tar_p, "w:gz") as tf:
        for p in ready:
            tf.add(p, arcname=f"isruc_phase4_ckpts/{p.name}")
    print(f"Built {tar_p.name}: {tar_p.stat().st_size / (1024*1024):.2f} MB", flush=True)

    existing_root = _list_names(DRIVE_ROOT_ID)
    if tar_p.name not in existing_root:
        _upload_with_retry(tar_p, DRIVE_ROOT_ID, max_attempts=3)
    else:
        print(f"{tar_p.name} already in Drive root.", flush=True)
    print("ALL C2 UPLOADS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
