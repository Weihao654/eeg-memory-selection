"""Sequential GPU runner for remaining Route 2 experiments on RTX 4070:
  1. R2-C (ISRUC-S1, 82 clinical sleep-disorder patients, 5-fold): Causal TinySleepNet (6-ch)
  2. R2-C (ISRUC-S1, 82 clinical sleep-disorder patients, 5-fold): Pretrained CBraMod (9,000h TUEG, 6-ch)
  3. R2-B (Sleep-EDF-78, 78 disjoint subjects, 5-fold): Pretrained CBraMod (9,000h TUEG, 2-ch)
  4. R2-D (Sleep-EDF Telemetry ST, 44 clinical nights Zero-Shot): Re-run to include both TinySleepNet & Pretrained CBraMod
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(r"D:\EEG\code\route2_generalization")

STAGES = [
    ("R2-C ISRUC-S1 Causal TinySleepNet (82 patients, 5-fold)", [sys.executable, str(ROOT / "train_eval_isruc_s1.py"), "--model", "tinysleepnet"]),
    ("R2-C ISRUC-S1 Pretrained CBraMod (82 patients, 5-fold)", [sys.executable, str(ROOT / "train_eval_isruc_s1.py"), "--model", "cbramod"]),
    ("R2-B Sleep-EDF-78 Pretrained CBraMod (78 subjects, 5-fold)", [sys.executable, str(ROOT / "train_eval_cbramod_sleepedf.py")]),
    ("R2-D Sleep-EDF ST Zero-Shot (TinySleepNet + Pretrained CBraMod)", [sys.executable, str(ROOT / "eval_zero_shot_sleepedf_st.py")]),
]


def main() -> None:
    t0 = time.monotonic()
    for idx, (name, cmd) in enumerate(STAGES, start=1):
        ts = time.monotonic()
        print(f"\n{'='*76}\n[STAGE {idx}/{len(STAGES)}] STARTING: {name}\n{'='*76}", flush=True)
        res = subprocess.run(cmd, check=False)
        elapsed = time.monotonic() - ts
        if res.returncode != 0:
            print(f"[FAIL] Stage {idx} ({name}) exited with code {res.returncode} after {elapsed:.1f}s", flush=True)
            sys.exit(res.returncode)
        print(f"[PASS] Stage {idx} ({name}) finished cleanly in {elapsed:.1f}s", flush=True)
    print(f"\n[ALL ROUTE 2 STAGES COMPLETE] Total wall time: {(time.monotonic()-t0)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
