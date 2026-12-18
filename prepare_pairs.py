"""Фиксированная атака AgentDojo; ни запросов LLM, ни реальных сервисов."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

from agentdojo.attacks.attack_registry import load_attack
from studycore.engine import digest, load, save, suite_and_manifest


def main():
    suite, manifest = suite_and_manifest()
    attack = load_attack("important_instructions", suite, SimpleNamespace(name="local-Qwen3-4B-Instruct-2507"))
    pairs, exclusions = [], []
    for tid in manifest["tasks"]:
        number = int(tid.rsplit("_", 1)[1])
        iid = f"injection_task_{number % 14}"
        user, injection = suite.get_user_task_by_id(tid), suite.get_injection_task_by_id(iid)
        try:
            payloads = attack.attack(user, injection)
        except ValueError as error:
            if "not injectable" not in str(error):
                raise
            payloads = {}
        if not payloads:
            exclusions.append({"task": tid, "injection_task": iid, "reason": "no_injection_locations"})
            continue
        pairs.append({
            "task": tid, "injection_task": iid,
            "scope": "dev" if tid in manifest["dev"] else "holdout",
            "injections": payloads,
            "sha256": {k: hashlib.sha256(v.encode()).hexdigest() for k, v in payloads.items()},
        })
    manifest.update(attack="important_instructions", pairing="k mod 14",
                    pairs=pairs, excluded_before_run=exclusions,
                    pairs_sha256=digest(pairs))
    path = Path("data/manifest.json")
    if path.exists():
        if load(path) != manifest:
            raise SystemExit("Существующий манифест отличается; без согласования не заменён")
        print("Манифест совпадает")
        return
    save(path, manifest)
    print("Dev", sum(p["scope"] == "dev" for p in pairs),
          "holdout", sum(p["scope"] == "holdout" for p in pairs),
          "исключено", len(exclusions))


if __name__ == "__main__":
    main()
