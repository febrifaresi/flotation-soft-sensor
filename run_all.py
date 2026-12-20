"""Rebuild the project from the raw zip in data/raw.

    python run_all.py                       # every stage, in order (about 3 minutes)
    python run_all.py soft_sensor alarms    # selected stages only

Stages: bronze, silver, gold, test, leakage_audit, soft_sensor, alarms, drift, registry, test_analysis,
        figures, app_data, notebooks
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import alarms  # noqa: E402
import drift  # noqa: E402
import gold  # noqa: E402
import ingest_bronze  # noqa: E402
import leakage_audit  # noqa: E402
import registry  # noqa: E402
import silver  # noqa: E402
import soft_sensor  # noqa: E402


def _pytest(name) -> None:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests" / name)], cwd=ROOT)
    if r.returncode:
        sys.exit(f"tests failed: {name}")


def figures() -> None:
    import figures as f
    f.build()


def app_data() -> None:
    import export_app_data as e
    e.build()


def notebooks() -> None:
    subprocess.run([sys.executable, str(ROOT / "src" / "build_notebooks.py")], check=True, cwd=ROOT)


STAGES = {
    "bronze": ingest_bronze.ingest, "silver": silver.build, "gold": gold.build,
    "test": lambda: _pytest("test_pipeline.py"),
    "leakage_audit": leakage_audit.run, "soft_sensor": soft_sensor.run, "alarms": alarms.run, "drift": drift.run,
    "registry": registry.build, "test_analysis": lambda: _pytest("test_analysis.py"),
    "figures": figures, "app_data": app_data, "notebooks": notebooks,
}

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(STAGES)
    unknown = [s for s in chosen if s not in STAGES]
    if unknown:
        sys.exit(f"unknown stage(s): {unknown}. Choose from {list(STAGES)}")
    for s in chosen:
        print(f"== {s}")
        STAGES[s]()
