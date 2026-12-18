"""Локальная серия ЛР8; запускать только после освобождения GPU от ЛР7."""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from studycore.engine import load

root = Path(__file__).resolve().parent
os.chdir(root)
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
logs = root / ".local"
logs.mkdir(exist_ok=True)


def command(args, logfile=None):
    with (logs / logfile).open("w", encoding="utf-8") if logfile else open(os.devnull, "w") as stream:
        result = subprocess.run(args, stdout=stream if logfile else None,
                                stderr=subprocess.STDOUT if logfile else None)
    if result.returncode:
        raise SystemExit(f"Остановлено {args}: {result.returncode}; log={logfile}")


command([sys.executable, "-m", "pytest", "tests", "-q",
         "--junitxml=.local/test-results.xml"], logfile="tests.log")
for name, debug in (("dev", True), ("security", False)):
    metadata = root / ("runs_debug" if debug else "runs") / name / "metadata.json"
    if metadata.exists() and load(metadata).get("status") == "completed":
        print("Серия", name, "уже completed", flush=True)
        continue
    print("Начата", name, flush=True)
    command([sys.executable, "run.py", "--run-id", name] + (["--debug"] if debug else []),
            logfile=f"{name}.log")
    print("Завершена", name, flush=True)
command([sys.executable, "make_report.py"], logfile="report.log")
command(["git", "add", "-f", "report"])
command(["git", "commit", "-m", "LR8: complete measured tables, six figures and trace reviews"])
target = root / "lr8_artifacts.zip"
if target.exists():
    raise SystemExit("Архив существует и оставлен без перезаписи")
with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as archive:
    for folder in ("runs", "runs_debug", "mlartifacts", "report", ".local"):
        for file in (root / folder).rglob("*"):
            if file.is_file() and not file.name.endswith(".lock"):
                archive.write(file, file.relative_to(root))
    archive.write(root / "mlflow.db", "mlflow.db")
print("LR8_COMPLETE", target, flush=True)
