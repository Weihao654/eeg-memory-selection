"""Paths and small persistence helpers for the isolated baseline run."""
import datetime
import hashlib
import json
import math
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
E = ROOT / "experiments" / "sleepedf_random_small"
R = pathlib.Path(os.environ.get("EEG_MEMORY_RUN_DIR", ROOT / "runs" / "sleepedf_random_small" / "fold0")).expanduser().resolve()
L = R / "logs"
CONFIG_PATH = R / "config.json"
DATA_ROOT = pathlib.Path(os.environ.get("EEG_MEMORY_DATA_ROOT", "")).expanduser().resolve()


def now():
    return datetime.datetime.now(
        datetime.timezone(datetime.timedelta(hours=8))
    ).isoformat()


def load(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select(score, epoch, best):
    if not math.isfinite(score):
        raise ValueError("Nonfinite complete-validation selector")
    return best is None or score > best["val_kappa"]


def publish(path, writer):
    path = pathlib.Path(path)
    temporary = path.with_name(path.name + ".partial")
    writer(temporary)
    os.replace(temporary, path)
