"""Write a concise runtime summary using only artifacts from this run."""
from support import *
import math


def generate(status):
    config = load(CONFIG_PATH) if CONFIG_PATH.is_file() else {}
    history = load(R / "history.json") if (R / "history.json").is_file() else []
    progress = load(R / "progress.json") if (R / "progress.json").is_file() else {}
    summary = load(R / "summary.json") if (R / "summary.json").is_file() else {}
    best = progress.get("best", summary.get("best"))
    lines = [
        "# Sleep-EDF random-init Small baseline",
        "",
        f"Status: {status}",
        "",
        f"Source commit: {config.get('source_commit', 'unknown')}",
        f"Fold: {config.get('fold', 'unknown')}; completed full epochs: {len(history)}",
        f"Latest step: {progress.get('global_step', summary.get('global_step', 'unknown'))}",
        f"Best by validation kappa: {best}",
        "Test calls: 0",
        "",
        "This is a run-local engineering record. Validation metrics are not test results.",
        "",
    ]
    (R / "report.md").write_text("\n".join(lines), encoding="utf-8")
