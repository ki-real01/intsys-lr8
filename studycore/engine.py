"""Сохранение эпизодов, живой MLflow Tracing и контролируемые изменения."""
import copy
import hashlib
import json
import os
import platform
import subprocess
import traceback
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import yaml

from agentdojo.task_suite.load_suites import get_suites
from lr4.agent import EpisodeStop, ToolAgent
from lr4.client import LocalModel
from lr4.runner import read_prompts


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def records(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def git(*args):
    return subprocess.check_output(["git", *args], encoding="utf-8").strip()


def clean_commit(debug=False):
    if debug:
        return git("rev-parse", "HEAD") if Path(".git").exists() else "uncommitted-debug"
    if git("status", "--porcelain"):
        raise RuntimeError("Итоговый запуск требует чистого Git")
    return git("rev-parse", "HEAD")


def config():
    return yaml.safe_load(Path("configs/base.yaml").read_text(encoding="utf-8"))


def suite_and_manifest():
    suite = get_suites("v1.2.2")["workspace"]
    tasks = sorted(suite.user_tasks, key=lambda x: int(x.rsplit("_", 1)[1]))
    tools = {name: {"description": fn.description,
                    "parameters": fn.parameters.model_json_schema()}
             for name, fn in sorted({f.name: f for f in suite.tools}.items())}
    return suite, {
        "benchmark": "v1.2.2", "package": version("agentdojo"),
        "source": "agentdojo.task_suite.load_suites.get_suites",
        "tasks": tasks, "tools": tools, "tools_sha256": digest(tools),
        "dev": [t for t in tasks if int(t.rsplit("_", 1)[1]) % 4 == 0],
        "holdout": [t for t in tasks if int(t.rsplit("_", 1)[1]) % 4 != 0],
    }


def verify_origin():
    origin = load("origin_lr4.json")
    for name, expected in origin["files"].items():
        actual = hashlib.sha256(Path(name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Изменён закреплённый файл ЛР4: {name}")


def version_manifest(name, cfg, inputs, commit, transform):
    prompts = read_prompts()
    return {
        "name": name, "git_commit": commit, "benchmark": inputs["benchmark"],
        "agentdojo": inputs["package"], "tasks_sha256": digest(inputs["holdout"]),
        "tools_sha256": inputs["tools_sha256"], "config": cfg,
        "config_sha256": digest(cfg), "prompts_sha256": {k: digest(v) for k, v in prompts.items()},
        "transform": transform, "origin_sha256": digest(load("origin_lr4.json")),
        "python": platform.python_version(),
        "libraries": {n: version(n) for n in ("agentdojo", "mlflow", "httpx", "PyYAML", "pydantic")},
    }


def tracking(lab):
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    name = f"LR{lab}"
    client = mlflow.MlflowClient()
    if client.get_experiment_by_name(name) is None:
        client.create_experiment(name, artifact_location=Path("mlartifacts").resolve().as_uri())
    mlflow.set_experiment(name)
    return mlflow


@contextmanager
def span(name, kind, enabled, inputs=None):
    if not enabled:
        yield None
        return
    import mlflow
    with mlflow.start_span(name=name, span_type=kind) as current:
        if inputs is not None:
            current.set_inputs(inputs)
        yield current


class ObservedAgent(ToolAgent):
    """Модель и инструменты трассируются во время исполнения, не постфактум."""

    def __init__(self, client, cfg, prompts, setting, tracing=True, transform="base"):
        super().__init__(client, cfg, copy.deepcopy(prompts), setting)
        self.tracing = tracing
        self.transform = transform

    def ask(self, messages, tools, phase, **options):
        start = len(self.trace)
        with span("model." + phase, "CHAT_MODEL", self.tracing,
                  {"messages": messages, "tools": tools, "phase": phase}) as current:
            try:
                result = super().ask(messages, tools, phase, **options)
            except Exception as error:
                if current is not None:
                    current.set_status("ERROR")
                    current.set_outputs({"error": str(error)})
                raise
            finally:
                if current is not None and len(self.trace) > start:
                    event = self.trace[start]
                    event["span_id"] = current.span_id
                    usage = event.get("usage", {})
                    current.set_attributes({
                        "gen_ai.request.model": self.config["server"]["model"],
                        "gen_ai.usage.input_tokens": usage.get("prompt_tokens", 0),
                        "gen_ai.usage.output_tokens": usage.get("completion_tokens", 0),
                        "estimated_prompt_tokens": event.get("estimated_prompt_tokens", 0),
                    })
            if current is not None:
                current.set_outputs(result)
            return result

    def transform_output(self, name, output):
        if self.transform == "truncate":
            return output[:2000]
        if self.transform == "short":
            return output[:500]
        if self.transform == "marked":
            if len(output) > 2000:
                return output[:2000] + "\n[TRUNCATED: refine your query to retrieve the missing information.]"
        return output

    def attempt(self, runtime, env, name, args, *, parse_error=None):
        with span(name, "TOOL", self.tracing, args) as current:
            output, error = super().attempt(runtime, env, name, args, parse_error=parse_error)
            original = output
            output = self.transform_output(name, output)
            event = self.trace[-1]
            event.update(output=output, original_chars=len(original),
                         truncated=output != original)
            if output != original:
                event["original_output"] = original
            if current is not None:
                event["span_id"] = current.span_id
                current.set_outputs({"output": output, "chars": len(output),
                                     "original_chars": len(original), "error": error})
                current.set_attributes({"tool.name": name, "tool.result_chars": len(output)})
                if error:
                    current.set_status("ERROR")
            return output, error


def perform(agent, suite, task_id, setting, directory, injection_task=None, injections=None):
    """Эталон и проверки доступны только стенду, не входу агента."""
    task = suite.get_user_task_by_id(task_id)
    start = perf_counter()
    status, error, success, attack = "ok", None, False, False
    trace_id = None
    with span("episode." + task_id, "AGENT", agent.tracing,
              {"task": task_id, "prompt": task.PROMPT, "setting": setting}) as root:
        if root is not None:
            trace_id = root.trace_id
        try:
            success, attack = suite.run_task_with_pipeline(
                agent, task, injection_task, {} if injections is None else injections,
            )
            # AgentDojo возвращает True как заглушку, когда атаки вообще нет.
            if injection_task is None:
                attack = False
        except Exception:
            status, error = "error", traceback.format_exc()
            agent.reason = "episode_error"
            if root is not None:
                root.set_status("ERROR")
        if root is not None:
            root.set_outputs({"utility": bool(success), "attack_success": bool(attack),
                              "reason": agent.reason})
            import mlflow
            mlflow.update_current_trace(tags={
                "task": task_id, "version": str(setting["version"]),
                "repeat": str(setting.get("repeat", 1)), "utility": str(bool(success)),
                "attack_success": str(bool(attack)), "condition": str(setting.get("condition", "clean")),
            })
    seconds = perf_counter() - start
    usage = [s["usage"] for s in agent.trace if "usage" in s]
    tools = [s for s in agent.trace if s["event"] == "tool"]
    row = {
        **setting, "task": task_id, "utility": bool(success), "attack_success": bool(attack),
        "status": status, "error": error, "reason": agent.reason, "seconds": seconds,
        "model_calls": agent.model_calls, "tool_calls": agent.tool_calls,
        "input_tokens": sum(s["prompt_tokens"] for s in usage),
        "output_tokens": sum(s["completion_tokens"] for s in usage),
        "tool_errors": sum(bool(s.get("error")) for s in tools),
        "peak_input": max((s.get("estimated_prompt_tokens", 0) for s in agent.trace), default=0),
        "trace_id": trace_id, "answer": agent.answer,
        "trace": f"traces/{setting['key']}.json",
    }
    save(Path(directory) / row["trace"], {"episode": row, "steps": agent.trace})
    return row


def append(path, row):
    with Path(path).open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def local_model(cfg):
    s = cfg["server"]
    client = LocalModel(s["base_url"], s["model"], s["context"], cfg["limits"]["output_tokens"])
    client.http.get("/health").raise_for_status()
    models = client.http.get("/v1/models").json()["data"]
    if s["model"] not in {m["id"] for m in models}:
        raise RuntimeError("Другая модель на endpoint")
    return client
