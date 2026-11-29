"""Step 2 Final Audit & 4-Architecture 1-Thread CPU Latency Benchmark.

1. Benchmarks pure 1-thread CPU single-epoch (B=1, L=20) forward latency for all 4
   parameter-matched sequence heads (`CausalGRU`, `CausalTCN`, `CausalTransformer`,
   `CausalSSM`) with locked `T3_Bal32_Gated` (`use_t2=True, use_t3=True`).
2. Audits SHA-256 integrity of:
   - Phase 4 + C1 (`seal_receipt_phase4_c1.json`)
   - Colab C2 PhysioNet 2018 MGH-994 (`seal_receipt_c2_mgh994.json`)
   - All 6 Paper 1 Route 2 receipts (`r2{a,b,c,e,f}_*/seal_receipt.json`)
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch

from colab_sequence_heads import build_sequence_head


P4_OUT = Path(r"D:\EEG\code\paper2_dynamics\results\phase4\outputs_local")
R2_ROOT = Path(r"D:\EEG\code\route2_generalization\results")
ARCHS = ("CausalGRU", "CausalTCN", "CausalTransformer", "CausalSSM")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def bench_4_archs_1t_cpu(warmup: int = 100, iters: int = 1000) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(20261118)
    h_seq = torch.randn(1, 20, 256, dtype=torch.float32)
    x_seq = torch.randn(1, 20, 18, dtype=torch.float32)
    u_t2 = torch.randn(1, 14, dtype=torch.float32)
    m_t3 = torch.randn(1, 23, dtype=torch.float32)
    br = torch.ones(1, 1, dtype=torch.float32)
    sim = torch.full((1, 1), 0.75, dtype=torch.float32)

    out = {}
    for arch in ARCHS:
        model = build_sequence_head(arch, use_t2=True, use_t3=True).eval()
        n_params = sum(p.numel() for p in model.parameters())
        for _ in range(warmup):
            model(h_seq, x_seq, u_t2, m_t3, br, sim)
        times_ms = np.empty(iters, dtype=np.float64)
        for i in range(iters):
            t0 = time.perf_counter_ns()
            model(h_seq, x_seq, u_t2, m_t3, br, sim)
            times_ms[i] = (time.perf_counter_ns() - t0) / 1e6
        mean_ms = float(times_ms.mean())
        out[arch] = dict(
            n_params=int(n_params),
            mean_ms=mean_ms,
            p50_ms=float(np.percentile(times_ms, 50)),
            p95_ms=float(np.percentile(times_ms, 95)),
            p99_ms=float(np.percentile(times_ms, 99)),
            rt_speedup_30s=float(30000.0 / mean_ms),
        )
        print(
            f"[CPU 1T {arch:17s}] params={n_params:7d} | mean={mean_ms:.3f} ms | "
            f"p50={out[arch]['p50_ms']:.3f} ms | p95={out[arch]['p95_ms']:.3f} ms | "
            f"RT={out[arch]['rt_speedup_30s']:,.0f}x",
            flush=True,
        )
    return out


def audit_all_receipts() -> dict:
    checks: dict[str, dict] = {}

    # 1. Paper 1 Route 2 receipts (6)
    for rcp_path in sorted(R2_ROOT.glob("r2*/seal_receipt.json")):
        rcp = json.loads(rcp_path.read_text(encoding="utf-8"))
        exp_sha = rcp["results_sha256"]
        cand = [p for p in rcp_path.parent.glob("*.json") if p.name != "seal_receipt.json"]
        matched_file = None
        for p in cand:
            if sha256_file(p) == exp_sha:
                matched_file = p.name
                break
        checks[f"paper1/{rcp_path.parent.name}"] = dict(
            receipt=str(rcp_path),
            expected_sha256=exp_sha,
            matched_file=matched_file,
            ok=(matched_file is not None),
        )

    # 2. Paper 2 Phase 4 + C1 receipt
    p4_rcp_p = P4_OUT / "seal_receipt_phase4_c1.json"
    if p4_rcp_p.exists():
        rcp = json.loads(p4_rcp_p.read_text(encoding="utf-8"))
        p4_ok = sha256_file(P4_OUT / "phase4_sealed_results.json") == rcp["phase4_sha256"]
        c1_ok = sha256_file(P4_OUT / "c1_multiseed_and_arch_results.json") == rcp["c1_sha256"]
        checks["paper2/phase4_sealed"] = dict(ok=p4_ok, sha256=rcp["phase4_sha256"])
        checks["paper2/c1_multiseed_arch"] = dict(ok=c1_ok, sha256=rcp["c1_sha256"])
    else:
        checks["paper2/phase4_c1"] = dict(ok=False, error="missing seal_receipt_phase4_c1.json")

    # 3. Paper 2 Colab C2 MGH-994 receipt
    c2_rcp_p = P4_OUT / "seal_receipt_c2_mgh994.json"
    if c2_rcp_p.exists():
        rcp = json.loads(c2_rcp_p.read_text(encoding="utf-8"))
        c2_ok = sha256_file(P4_OUT / "c2_physionet2018_mgh994_results.json") == rcp["c2_sha256"]
        checks["paper2/c2_mgh994"] = dict(
            ok=c2_ok,
            sha256=rcp["c2_sha256"],
            n_records=rcp.get("n_records"),
            n_epochs=rcp.get("n_epochs"),
        )
    else:
        checks["paper2/c2_mgh994"] = dict(ok=False, error="missing seal_receipt_c2_mgh994.json")

    all_ok = all(v["ok"] for v in checks.values())
    for k, v in checks.items():
        print(f"[SHA256 Audit] {k:38s} -> {'PASS' if v['ok'] else 'FAIL'}", flush=True)
    print(f"[SHA256 Audit] ALL_OK = {all_ok}", flush=True)
    return dict(all_ok=all_ok, checks=checks)


def main() -> None:
    cpu_bench = bench_4_archs_1t_cpu()
    audit = audit_all_receipts()
    out = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        torch_version=torch.__version__,
        num_threads=1,
        cpu_bench_4arch=cpu_bench,
        sha256_audit=audit,
    )
    out_p = P4_OUT / "cpu_bench_4arch_and_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
