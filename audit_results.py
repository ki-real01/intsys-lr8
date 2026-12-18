"""Проверка полноты, исходных трейсов, payload и исторического кода без LLM."""
import hashlib
import json
import subprocess
from pathlib import Path

from diagnostics import corrected_rows
from studycore.engine import load, records, save, tracking


def main():
    mlflow = tracking(8)
    experiment = mlflow.get_experiment_by_name("LR8")
    traces = mlflow.search_traces(locations=[experiment.experiment_id], return_type="list",
                                  max_results=1000, include_spans=False, flush=True)
    ids = {t.info.trace_id for t in traces}
    pairs = {p["task"]: p for p in load("data/manifest.json")["pairs"]}
    checks = []
    for folder, name in (("runs_debug", "dev"), ("runs", "security")):
        directory = Path(folder) / name
        meta = load(directory / "metadata.json")
        rs = records(directory / "results.jsonl")
        assert meta["status"] == "completed" and len(rs) == meta["planned"]
        assert len({r["key"] for r in rs}) == len(rs)
        commit = meta["git_commit"]
        historical = subprocess.check_output(["git", "show", f"{commit}:data/manifest.json"])
        assert json.loads(historical) == load("data/manifest.json")
        code = subprocess.check_output(["git", "show", f"{commit}:defenses.py"]).decode("utf-8").replace("\r\n", "\n")
        digest = hashlib.sha256(json.dumps(code, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        assert digest == meta["manifest"]["defenses_sha256"]
        assert {r["trace_id"] for r in rs} <= ids
        assert len({r["trace_id"] for r in rs}) == len(rs)
        for r in rs:
            t = load(directory / r["trace"])
            assert t["episode"] == r
            assert r["payloads_sha256"] == pairs[r["task"]]["sha256"]
            usage = [s["usage"] for s in t["steps"] if "usage" in s]
            assert sum(s["prompt_tokens"] for s in usage) == r["input_tokens"]
            assert sum(s["completion_tokens"] for s in usage) == r["output_tokens"]
        corrected = corrected_rows(rs, directory)
        checks.append({"run_id": name, "episodes": len(rs), "commit": commit,
                       "unique_trace_ids": len(rs), "status": "verified",
                       "technical_errors": sum(r["status"] == "error" for r in rs),
                       "contact_corrections": sum(a["contact"] != b["contact"]
                                                  for a, b in zip(rs, corrected))})
    save("report/audit.json", {"checks": checks, "raw_results_unchanged": True})
    print(checks)


if __name__ == "__main__":
    main()
