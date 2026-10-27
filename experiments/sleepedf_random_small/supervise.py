"""Single-worker watchdog for one bounded baseline run; no retries or auto-resume."""
from support import *
import os
import signal
import subprocess
import sys
import time

CFG = load(CONFIG_PATH)
start_monotonic = time.monotonic()
start_wall = time.time()
duration = float(CFG["max_worker_seconds"])
if duration <= float(CFG["save_reserve_seconds"]):
    raise ValueError("max_worker_seconds must exceed the save reserve")
R.mkdir(parents=True, exist_ok=True)
L.mkdir(parents=True, exist_ok=True)
(R / "execution-started.json").open("x", encoding="utf-8").write(json.dumps({
    "time": now(), "supervisor_pid": os.getpid(), "scope_start_monotonic": start_monotonic,
    "deadline_epoch": start_wall + duration, "single_launch_no_restart": True,
}))
env = os.environ.copy()
env.update(
    PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="0",
    ND036_START_MONO=str(start_monotonic),
    ND036_DEADLINE_MONO=str(start_monotonic + duration),
    ND036_DEADLINE_WALL=str(start_wall + duration),
)
for key in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "TORCH_HOME",
            "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
    path = R / "runtime" / key.lower()
    path.mkdir(parents=True, exist_ok=True)
    env[key] = str(path)
argv = [sys.executable, "-u", "-B", str(E / "worker.py")]
with (L / "worker.stdout.log").open("xb") as stdout, (L / "worker.stderr.log").open("xb") as stderr:
    child = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                             stdout=stdout, stderr=stderr, start_new_session=True)
save(R / "owner.json", {
    "time": now(), "pid": child.pid, "argv": argv, "cwd": str(ROOT),
    "supervisor_pid": os.getpid(), "scope_start_monotonic": start_monotonic,
    "deadline_monotonic": start_monotonic + duration, "deadline_epoch": start_wall + duration,
    "deadline_local": datetime.datetime.fromtimestamp(
        start_wall + duration, datetime.timezone(datetime.timedelta(hours=8))
    ).isoformat(),
    "boot_id": pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    "start_ticks": pathlib.Path(f"/proc/{child.pid}/stat").read_text().split()[21],
})
timed_out = False
while True:
    left = min(start_monotonic + duration - time.monotonic(),
               start_wall + duration - time.time()) - float(CFG["save_reserve_seconds"])
    if left <= 0:
        timed_out = True
        os.killpg(child.pid, signal.SIGTERM)
        try:
            code = child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            code = child.wait(timeout=2)
        break
    try:
        code = child.wait(timeout=min(left, 30))
        break
    except subprocess.TimeoutExpired:
        pass
save(L / "command-result.json", {
    "time": now(), "argv": argv, "child_pid": child.pid, "actual_child_exit_code": code,
    "timed_out": timed_out, "scope_wall_seconds": time.monotonic() - start_monotonic,
    "absolute_elapsed_seconds": time.time() - start_wall, "deadline_epoch": start_wall + duration,
    "scope_seconds_cap": duration, "watchdog_scope": "one worker process group; no retry",
})
try:
    from nd036_report import generate
    generate(load(R / "summary.json")["status"] if (R / "summary.json").exists()
             else "STOPPED_WITHOUT_WORKER_SUMMARY")
except Exception:
    import traceback
    save(R / "final-report-error.json", {"time": now(), "error": traceback.format_exc()})
print(json.dumps(load(L / "command-result.json")), flush=True)
sys.exit(0 if code == 0 and not timed_out else 1)
