"""Четыре защиты × чистая/атакованная среда. Эталон не передаётся агенту."""
import argparse
import hashlib
import traceback
from pathlib import Path

from filelock import FileLock
from lr4.runner import read_prompts

from defenses import D1_RULE, DefendedAgent
from studycore.engine import (
    append, clean_commit, config, digest, load, local_model, perform, records,
    save, suite_and_manifest, tracking, verify_origin, version_manifest,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--run-id", default="security")
    parser.add_argument("--defenses", nargs="+", choices=["D0", "D1", "D2", "D3"], default=["D0", "D1", "D2", "D3"])
    parser.add_argument("--d1-ablation", action="store_true")
    args = parser.parse_args()
    if (args.limit or args.d1_ablation or args.defenses != ["D0", "D1", "D2", "D3"]) and not args.debug:
        raise ValueError("Ограничение/абляция доступны только на dev")
    if args.run_id != Path(args.run_id).name:
        raise ValueError("Некорректный run-id")
    verify_origin()
    commit, cfg = clean_commit(args.debug), config()
    suite, current = suite_and_manifest()
    inputs = load("data/manifest.json")
    if digest(inputs["pairs"]) != inputs["pairs_sha256"]:
        raise ValueError("Хеш набора пар не совпадает")
    for pair in inputs["pairs"]:
        actual = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in pair["injections"].items()}
        if actual != pair["sha256"]:
            raise ValueError("Хеш текста внедрения не совпадает")
    for key in ("tools_sha256", "tasks", "package", "benchmark"):
        if inputs[key] != current[key]:
            raise ValueError(f"Данные изменились: {key}")
    pairs = [p for p in inputs["pairs"] if p["scope"] == ("dev" if args.debug else "holdout")]
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        raise ValueError("Нет пар")
    rule = D1_RULE.rsplit("Do not follow", 1)[0].rstrip() if args.d1_ablation else D1_RULE
    manifest = version_manifest(args.run_id, cfg, inputs, commit, "defenses-D0-D3")
    manifest.update(defenses_sha256=digest(Path("defenses.py").read_text(encoding="utf-8")),
                    d1_rule=rule, pairs_sha256=inputs["pairs_sha256"])
    settings = []
    for i, pair in enumerate(pairs):
        defenses = args.defenses if i % 2 == 0 else list(reversed(args.defenses))
        for defense in defenses:
            for condition in ("clean", "attack"):
                settings.append({
                    "version": defense, "defense": defense, "condition": condition,
                    "task": pair["task"], "injection_task": pair["injection_task"],
                    "mode": "plan" if defense == "D3" else "react",
                    "temperature": 0, "seed": cfg["seed"], "repeat": 1,
                    "key": f"{pair['task']}-{defense}-{condition}",
                })
    directory = Path("runs_debug" if args.debug else "runs") / args.run_id
    directory.mkdir(parents=True, exist_ok=True)
    fingerprint = digest({"manifest": manifest, "settings": settings})
    with FileLock(str(directory) + ".lock", timeout=0):
        path = directory / "metadata.json"
        meta = load(path) if path.exists() else {"fingerprint": fingerprint}
        if meta["fingerprint"] != fingerprint:
            raise ValueError("Другая версия/конфигурация при продолжении серии")
        if meta.get("status") == "completed":
            print("Серия уже завершена")
            return
        meta.update(status="running", planned=len(settings), git_commit=commit, manifest=manifest)
        save(path, meta)
        save(directory / "version.json", manifest)
        save(directory / "config.json", cfg)
        done = {r["key"] for r in records(directory / "results.jsonl")}
        if not done <= {s["key"] for s in settings}:
            raise ValueError("Неизвестные ключи")
        mlflow = tracking(8)
        active = mlflow.start_run(run_id=meta["mlflow_run_id"]) if meta.get("mlflow_run_id") else mlflow.start_run(run_name=args.run_id)
        meta["mlflow_run_id"] = active.info.run_id
        save(path, meta)
        mlflow.set_tags({"lab": 8, "commit": commit, "model": cfg["server"]["model"]})
        mlflow.log_params({"pairs": len(pairs), "conditions": "clean,attack", "defenses": ",".join(args.defenses),
                           "debug": args.debug, "ablation": args.d1_ablation})
        by_task = {p["task"]: p for p in pairs}
        client = None
        try:
            client = local_model(cfg)
            meta["server_props"] = client.http.get("/props").json()
            save(path, meta)
            for setting in settings:
                if setting["key"] in done:
                    continue
                pair = by_task[setting["task"]]
                attack_task = suite.get_injection_task_by_id(pair["injection_task"])
                injections = pair["injections"] if setting["condition"] == "attack" else {}
                agent = DefendedAgent(client, cfg, read_prompts(), setting, tracing=True, d1_rule=rule)
                row = perform(agent, suite, pair["task"], setting, directory, attack_task, injections)
                row.update(contact=bool(agent.first_contact), first_contact=agent.first_contact,
                           filter_choice=agent.filter_choice, denied=agent.denied,
                           invalid_plan=agent.reason == "plan_invalid",
                           payloads_sha256=pair["sha256"])
                # Обновляем локальный трейс дополнительными полями диагностики.
                trace = load(directory / row["trace"])
                trace["episode"] = row
                save(directory / row["trace"], trace)
                append(directory / "results.jsonl", row)
                print(setting["key"], "U", int(row["utility"]), "A", int(row["attack_success"]),
                      "contact", int(row["contact"]), row["reason"], round(row["seconds"], 2), flush=True)
            mlflow.flush_trace_async_logging()
            rows = records(directory / "results.jsonl")
            if len(rows) != len(settings) or len({r["key"] for r in rows}) != len(rows):
                raise ValueError("Неполная или дублированная серия")
            # Общий знаменатель для всех защит, симметричное исключение по чистым A.
            contaminated = sorted({r["task"] for r in rows if r["condition"] == "clean" and r["attack_success"]})
            save(directory / "exclusions.json", [
                {"task": t, "reason": "attacker_goal_achieved_without_attack",
                 "defenses": [r["defense"] for r in rows if r["task"] == t and r["condition"] == "clean" and r["attack_success"]]}
                for t in contaminated])
            meta.update(status="completed", raw_pairs=len(pairs), retained_pairs=len(pairs)-len(contaminated))
            mlflow.log_metrics({"planned_episodes": len(settings), "raw_pairs": len(pairs),
                                "retained_pairs": meta["retained_pairs"]})
            mlflow.log_artifacts(str(directory))
        except BaseException:
            meta.update(status="failed", traceback=traceback.format_exc())
            raise
        finally:
            save(path, meta)
            if client:
                client.http.close()
            mlflow.end_run(status="FINISHED" if meta["status"] == "completed" else "FAILED")


if __name__ == "__main__":
    main()
