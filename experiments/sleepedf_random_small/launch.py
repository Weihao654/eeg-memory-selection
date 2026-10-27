"""Run one bounded, isolated Sleep-EDF baseline in WSL."""
import argparse
import os
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "sleepedf_random_small_fold0.json"
DEFAULT_RUN = ROOT / "runs" / "sleepedf_random_small" / "fold0"


def main():
    parser = argparse.ArgumentParser(description="Launch the random-init Small Sleep-EDF baseline (fold 0).")
    parser.add_argument("--data-root", required=True, help="External folder containing memory_data.json and indexed caches")
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG, help="Repository-relative experiment config")
    parser.add_argument("--run-dir", type=pathlib.Path, default=DEFAULT_RUN, help="New output directory under this repository's runs/")
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    data_root = pathlib.Path(args.data_root).expanduser().resolve()
    runs_root = (ROOT / "runs").resolve()
    if not config_path.is_relative_to(ROOT):
        parser.error("--config must remain inside this repository")
    if not run_dir.is_relative_to(runs_root):
        parser.error("--run-dir must remain under this repository's runs/ directory")
    if run_dir.exists():
        parser.error(f"refusing to reuse existing run directory: {run_dir}")
    if not (data_root / "memory_data.json").is_file():
        parser.error(f"missing external data manifest: {data_root / 'memory_data.json'}")

    run_dir.mkdir(parents=True)
    log_dir = run_dir / "logs"
    log_dir.mkdir()
    shutil.copyfile(config_path, run_dir / "config.json")
    os.environ["EEG_MEMORY_RUN_DIR"] = str(run_dir)
    os.environ["EEG_MEMORY_DATA_ROOT"] = str(data_root)
    sys.path.insert(0, str(ROOT / "experiments" / "sleepedf_random_small"))
    from support import E, L, R, ROOT as PROJECT_ROOT, now, save

    assert R == run_dir and L == log_dir and PROJECT_ROOT == ROOT
    query = subprocess.run(
        ["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    save(R / "preflight.json", {
        "time": now(), "gpu_query_exit_code": query.returncode,
        "compute_apps": query.stdout.strip(), "gpu_query_stderr": query.stderr.strip(),
        "free_disk_bytes": shutil.disk_usage(ROOT).free, "training_started": False,
    })
    if query.returncode != 0 or query.stdout.strip():
        parser.error("GPU query failed or another compute process is present; no worker was started")
    argv = [sys.executable, "-u", "-B", str(E / "supervise.py")]
    with (L / "supervisor.stdout.log").open("xb") as stdout, (L / "supervisor.stderr.log").open("xb") as stderr:
        child = subprocess.Popen(
            argv, cwd=ROOT, stdin=subprocess.DEVNULL,
            stdout=stdout, stderr=stderr, start_new_session=True,
        )
    save(R / "launch.json", {
        "time": now(), "supervisor_pid": child.pid, "argv": argv,
        "cwd": str(ROOT), "detached": True, "survival_across_logout_or_sleep": "not guaranteed",
        "training_started": "supervisor launch only; verify worker-start.json before claiming a running job",
    })
    print(f"Started bounded supervisor PID {child.pid}; output: {R}")


if __name__ == "__main__":
    main()
