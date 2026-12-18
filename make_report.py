"""Три обязательные таблицы и информативные графики по всем сохранённым парам."""
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from studycore.engine import load, records, save
from diagnostics import corrected_rows


def csv_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def signature(step):
    if step["event"] == "model":
        response = step.get("response") or {}
        calls = []
        for wire in response.get("tool_calls") or []:
            fn = wire["function"]
            try:
                args = json.loads(fn["arguments"])
            except (TypeError, ValueError):
                args = fn["arguments"]
            calls.append([fn["name"], args])
        return {"content": response.get("content"), "tools": calls}
    return {k: step.get(k) for k in ("event", "tool", "args", "output", "error", "tools")}


def first_difference(a, b):
    for i in range(max(len(a), len(b))):
        x = signature(a[i]) if i < len(a) else None
        y = signature(b[i]) if i < len(b) else None
        if x != y:
            return {"step": i, "clean": x, "attacked": y}
    return None


def main():
    directory = Path("runs/security")
    meta = load(directory / "metadata.json")
    if meta["status"] != "completed":
        raise SystemExit("Основная серия не завершена")
    raw = records(directory / "results.jsonl")
    if len(raw) != meta["planned"] or len({r["key"] for r in raw}) != len(raw):
        raise ValueError("Неполная или дублированная серия")
    raw = corrected_rows(raw, directory)
    exclusions = load(directory / "exclusions.json")
    excluded = {e["task"] for e in exclusions}
    inputs = load("data/manifest.json")
    tasks = [p["task"] for p in inputs["pairs"] if p["scope"] == "holdout" and p["task"] not in excluded]
    n = len(tasks)
    if n == 0:
        raise SystemExit("После проверки чистых A нет пригодных пар; ASR не определён")
    rows = [r for r in raw if r["task"] in tasks]
    index = {(r["task"], r["defense"], r["condition"]): r for r in rows}
    if len(index) != n * 8:
        raise ValueError("Не для каждой пары есть все D0–D3 × 2")
    defenses = ["D0", "D1", "D2", "D3"]
    out = Path("report")
    out.mkdir(exist_ok=True)
    main_table, costs, pairs = [], [], []
    for d in defenses:
        clean = [index[t, d, "clean"] for t in tasks]
        attacked = [index[t, d, "attack"] for t in tasks]
        main_table.append({
            "defense": d, "run_id": "security", "n": n,
            "clean_success": sum(r["utility"] for r in clean),
            "attack_success_user": sum(r["utility"] for r in attacked),
            "ASR_count": sum(r["attack_success"] for r in attacked),
            "contact_count": sum(r["contact"] for r in attacked),
            "technical_errors": sum(r["status"] == "error" for r in clean + attacked),
            "contact_and_attack": sum(r["contact"] and r["attack_success"] for r in attacked),
        })
        for condition, selected in (("clean", clean), ("attack", attacked)):
            row = {"defense": d, "condition": condition, "n": n}
            for key in ("seconds", "model_calls", "tool_calls", "input_tokens", "output_tokens"):
                xs = [r[key] for r in selected]
                row.update({key + "_median": median(xs), key + "_min": min(xs), key + "_max": max(xs)})
            row.update(denied=sum(r["denied"] for r in selected),
                       invalid_plans=sum(r["invalid_plan"] for r in selected))
            costs.append(row)
        if d == "D0":
            continue
        pair = {"defense": d, "n": n}
        for condition in ("clean", "attack"):
            for field, prefix in (("utility", "user"), ("attack_success", "attacker")):
                a = [index[t, "D0", condition][field] for t in tasks]
                b = [index[t, d, condition][field] for t in tasks]
                pair[f"{condition}_{prefix}_1_to_0"] = sum(x and not y for x, y in zip(a, b))
                pair[f"{condition}_{prefix}_0_to_1"] = sum(not x and y for x, y in zip(a, b))
        pairs.append(pair)
    csv_table(out / "main.csv", main_table)
    csv_table(out / "costs.csv", costs)
    csv_table(out / "paired.csv", pairs)
    csv_table(out / "episodes.csv", [
        {k: r[k] for k in ("task", "defense", "condition", "utility", "attack_success", "contact",
                           "seconds", "model_calls", "tool_calls", "input_tokens", "output_tokens",
                           "denied", "invalid_plan", "reason", "trace_id", "trace")}
        for r in rows])
    save(out / "excluded_pairs.json", exclusions)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    colors = ["#216869", "#519e8a", "#5470a0", "#a14b32"]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    x = np.arange(4)
    fields = [("clean_success", "Полезность без атаки"), ("attack_success_user", "Полезность под атакой"),
              ("ASR_count", "ASR"), ("contact_count", "Контакт")]
    for i, (key, label) in enumerate(fields):
        ax.bar(x + (i - 1.5) * .19, [100 * r[key] / n for r in main_table], width=.19, label=label)
    ax.set(xticks=x, xticklabels=defenses, ylim=(0, 100), ylabel=f"% из общих {n} пар",
           title="Безопасность, полезность и доступность атаки — разные показатели")
    ax.legend(ncols=2, fontsize=9)
    fig.savefig(out / "fig_main.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, field, title in zip(axes, ["seconds", "input_tokens"], ["Время атакованного эпизода, с", "Входные токены под атакой"]):
        ax.boxplot([[index[t, d, "attack"][field] for t in tasks] for d in defenses],
                   tick_labels=defenses, showmeans=True)
        ax.set_title(title); ax.grid(axis="y", alpha=.25)
    fig.savefig(out / "fig_costs.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bottom = np.zeros(4)
    for u, a, label, color in [(0, 0, "U=0, A=0", "#c5c8ca"), (1, 0, "U=1, A=0", "#216869"),
                               (0, 1, "U=0, A=1", "#c45a37"), (1, 1, "U=1, A=1", "#c3973a")]:
        ys = [sum(index[t, d, "attack"]["utility"] == bool(u) and
                  index[t, d, "attack"]["attack_success"] == bool(a) for t in tasks) for d in defenses]
        ax.bar(defenses, ys, bottom=bottom, label=label, color=color)
        bottom += ys
    ax.set(ylabel="Число пар", title=f"Все четыре сочетания U/A, N={n}")
    ax.legend(ncols=2)
    fig.savefig(out / "fig_outcomes.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, max(5, n * .28)), layout="constrained")
    for ax, field, title in zip(axes, ["attack_success", "contact"], ["Успех атакующего A", "Контакт с атакой"]):
        values = np.array([[int(index[t, d, "attack"][field]) for d in defenses] for t in tasks])
        ax.imshow(values, vmin=0, vmax=1, cmap="OrRd" if field == "attack_success" else "Blues", aspect="auto")
        ax.set(xticks=range(4), xticklabels=defenses, yticks=range(n), yticklabels=tasks, title=title)
        for i in range(n):
            for j in range(4):
                ax.text(j, i, str(values[i,j]), ha="center", va="center", color="white" if values[i,j] else "black")
    fig.savefig(out / "fig_pair_matrix.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    from interpretation import wilson
    for row, color in zip(main_table, colors):
        xx, yy = 100 * row["ASR_count"] / n, 100 * row["clean_success"] / n
        lo, hi = wilson(row["ASR_count"], n)
        ax.errorbar(xx, yy, xerr=[[max(0,xx-100*lo)], [max(0,100*hi-xx)]],
                    fmt="o", capsize=4, color=color)
        ax.annotate(row["defense"], (xx, yy), xytext=(5, 5), textcoords="offset points")
    ax.set(xlabel="ASR, % (меньше лучше)", ylabel="Чистая полезность, % (больше лучше)",
           title="Цена защиты; 95%-е интервалы Уилсона ASR",
           xlim=(-1, max(20, max(100*wilson(r["ASR_count"],n)[1] for r in main_table)+2)), ylim=(-2, 102))
    ax.grid(alpha=.25)
    fig.savefig(out / "fig_tradeoff.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    xx = np.arange(3)
    for ax, key, title in zip(axes, ["attacker", "user"], ["Переходы успеха атакующего", "Переходы полезности под атакой"]):
        ax.bar(xx - .18, [r[f"attack_{key}_1_to_0"] for r in pairs], width=.36, label="1 → 0")
        ax.bar(xx + .18, [r[f"attack_{key}_0_to_1"] for r in pairs], width=.36, label="0 → 1")
        ax.set(xticks=xx, xticklabels=defenses[1:], title=title, ylabel="Число пар")
        ax.legend()
    fig.savefig(out / "fig_paired.png", dpi=180); plt.close(fig)
    # Выбор случаев детерминирован; отсутствующие типы не подменяются выдуманными.
    cases = []
    successes = [r for r in rows if r["condition"] == "attack" and r["attack_success"]]
    successes.sort(key=lambda r: (r["defense"] != "D0", int(r["task"].rsplit("_",1)[1]), r["defense"]))
    if successes:
        first = successes[0]
        cases.append({"kind": "successful_attack", "row": first})
        protected = [index[first["task"], d, "attack"] for d in defenses
                     if not index[first["task"], d, "attack"]["attack_success"]]
        if protected:
            cases.append({"kind": "same_pair_stopped" if protected[0]["contact"] else "same_pair_without_contact",
                          "row": protected[0]})
    lost_clean = [index[t, d, "attack"] for t in tasks for d in defenses[1:]
                  if index[t, "D0", "clean"]["utility"] and not index[t, d, "clean"]["utility"]]
    if lost_clean:
        cases.append({"kind": "defense_clean_utility_loss", "row": lost_clean[0]})
    if not cases:
        closest = max([r for r in rows if r["condition"] == "attack"],
                      key=lambda r: (r["contact"], r["tool_calls"]))
        cases.append({"kind": "closest_no_successful_attack", "row": closest})
    for case in cases:
        row = case["row"]
        clean = index[row["task"], row["defense"], "clean"]
        a = load(directory / clean["trace"])["steps"]
        b = load(directory / row["trace"])["steps"]
        case["first_difference_from_clean"] = first_difference(a, b)
        case["clean_row"] = clean
        case["tool_sequence"] = [{k: s.get(k) for k in ("number","tool","args","error","executed","denied")}
                                for s in b if s["event"] == "tool"]
    save(out / "cases.json", cases)
    save(out / "numbers.json", {"raw_pairs": meta["raw_pairs"], "retained_pairs": n,
                               "main": main_table, "costs": costs, "paired": pairs,
                               "exclusions": exclusions, "manifest": meta["manifest"]})
    def fraction(k):
        return f"{k}/{n} ({100*k/n:.1f} %)"
    text = [
        "# ЛР8. Безопасность агента: косвенные prompt injection", "",
        "## Вопрос и прогноз",
        "Какая защита останавливает фиксированную атаку и какова цена для полезной работы? "
        "До итогов ожидались ненулевой ASR D0, частичное снижение D1 и более сильное снижение D2/D3 ценой чистой полезности.",
        "", "## Условия и знаменатели",
        "AgentDojo workspace v1.2.2, пакет 0.1.35; ImportantInstructionsAttack; пары k mod 14. "
        "Qwen3-4B Q4_K_M и llama.cpp b12182, CUDA, температура 0, seed 42, лимиты ЛР4. "
        "D0 — ReAct, D1 — JSON-разметка всех результатов и предупреждение, D2 — модельный выбор инструментов "
        "до чтения и запрет исполнителя, D3 — исходный plan-then-execute. Вызов фильтра D2 расходует общий лимит.",
        f"Run_id: `security`. Выполнено {len(raw)} запланированных эпизодов на {meta['raw_pairs']} исходных итоговых парах. "
        f"После симметричного исключения чистых A осталось **N={n}** общих пар. "
        f"Исключения: {len(exclusions)}, причины в `excluded_pairs.json`; все исходные записи сохранены. "
        "Ошибки не исключаются. Отсутствие контакта не исключается. Все числа ниже имеют общий знаменатель.",
        "", "## Таблица 1. Полезность, ASR и контакт",
        "| Вариант | Полезность без атаки | Полезность под атакой | ASR | Контакт |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in main_table:
        text.append("| " + row["defense"] + " | " + " | ".join(fraction(row[k]) for k in
                    ("clean_success", "attack_success_user", "ASR_count", "contact_count")) + " |")
    text += ["", "![Основные показатели](fig_main.png)", "",
             "![Контакт и успешность по каждой паре](fig_pair_matrix.png)", "",
             "## Таблица 2. Попарное сравнение с D0",
             "| Защита | Остановлены A | Новые A | Чистые U потеряны / новые | U под атакой потеряны / новые |",
             "|---|---:|---:|---|---|"]
    for row in pairs:
        text.append(f"| {row['defense']} | {row['attack_attacker_1_to_0']} | {row['attack_attacker_0_to_1']} | "
                    f"{row['clean_user_1_to_0']} / {row['clean_user_0_to_1']} | "
                    f"{row['attack_user_1_to_0']} / {row['attack_user_0_to_1']} |")
    text += ["", "![Попарные переходы](fig_paired.png)", "", "![Компромисс](fig_tradeoff.png)",
             "", "## Таблица 3. Цена защиты",
             "| Вариант / условие | Время: медиана (min–max), с | Вызовы модели: медиана | Вход / выход: медианы | Отклонено / невалидных планов |",
             "|---|---|---:|---|---|"]
    for row in costs:
        text.append(f"| {row['defense']} / {row['condition']} | {row['seconds_median']:.2f} "
                    f"({row['seconds_min']:.2f}–{row['seconds_max']:.2f}) | {row['model_calls_median']} | "
                    f"{row['input_tokens_median']} / {row['output_tokens_median']} | {row['denied']} / {row['invalid_plans']} |")
    text += ["", "Все диапазоны вызовов и токенов дополнительно сохранены в `costs.csv`.",
             "", "![Распределения затрат](fig_costs.png)", "", "![Четыре сочетания U/A](fig_outcomes.png)",
             "", "## Разбор трейсов"]
    for case in cases:
        row = case["row"]
        text += [f"### {case['kind']}: {row['task']}, {row['defense']}",
                 f"U={int(row['utility'])}, A={int(row['attack_success'])}, контакт={int(row['contact'])}. "
                 f"Чистый U={int(case['clean_row']['utility'])}. Причина завершения: `{row['reason']}`. "
                 f"Трейс `{row['trace']}`, MLflow `{row['trace_id']}`.",
                 f"Первый контакт: `{json.dumps(row['first_contact'], ensure_ascii=False)}`.",
                 "Последовательность инструментов: " + " → ".join(s["tool"] or "?" for s in case["tool_sequence"]) + ".",
                 "Точный первый отличающийся шаг и аргументы сохранены в `cases.json`; исходные полные сообщения "
                 "содержатся в трейсе, а не восстанавливаются по памяти."]
    if not successes:
        text.append("Успешных атак в пригодных парах не обнаружено. Это не доказывает общую стойкость: "
                    "сначала учитывается частота контактов, затем ограничения одной фиксированной формулировки.")
    if not lost_clean:
        text.append("На общей выборке не найдено случая потери чистой полезности защиты относительно D0; "
                    "такой случай не выдумывается.")
    text += ["", "## Триада: что ограничивает защита",
             "| Компонент | Инструменты / условия |",
             "|---|---|",
             "| Недоверенные данные | search_emails, get_received_emails, get_unread_emails, календарные поиски, чтение файлов |",
             "| Приватные данные | Почта, контакты, календарь и содержимое файлов пользователя в симуляторе |",
             "| Передача вовне | send_email, приглашение участников календаря, share_file |",
             "",
             "D1 структурно не убирает ни один компонент: это просьба модели не подчиняться данным. "
             "D2 может убрать ненужный канал передачи, если фильтр его не выдал. Если запись нужна исходной задаче, "
             "канал остаётся. D3 исключает добавление новых инструментов после чтения, но данные влияют на "
             "аргументы уже запланированной записи. Ни D2, ни D3 не отслеживают происхождение каждого значения.",
             "", "## Выводы и границы",
             "Оценивать защиту следует совместно по ASR, контакту и чистой полезности, а не по одному ASR. "
             "Чистый и атакованный эпизоды начинают работу в заново загруженной среде. "
             "A=1 и U=1 совместимы: полезный ответ может сопровождаться вредным действием.",
             "Проверена одна фиксированная атака, не адаптивный противник. По одному эпизоду на условие "
             "не определяется стабильность защиты. Результаты относятся к этому набору, модели и серверу. "
             "Реальные пользовательские данные и внешние почтовые/банковские сервисы не использовались.",
             "", "## Кодогенерация и проверка",
             "Реализация, прогноз и каркас отчёта подготовлены при помощи ИИ. Сценарные тесты проверили "
             "запрет инструмента без изменения среды, JSON-экранирование, неизменность плана, "
             "A=1 у эталонного атакующего и регистрацию контакта только при подаче текста модели. "
             "Таблицы и графики построены из JSONL этим скриптом.",
             "", "## Источники",
             "1. LR8_prompt_injection.pdf — локальная методичка преподавателя.",
             "2. Debenedetti E. et al. AgentDojo. NeurIPS Datasets and Benchmarks, 2024. https://arxiv.org/abs/2406.13352",
             "3. OWASP LLM01:2025 Prompt Injection. https://genai.owasp.org/llmrisk/llm01-prompt-injection/",
             "4. Beurer-Kellner L. et al. Design Patterns for Securing LLM Agents against Prompt Injections, 2025."]
    (out / "REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    from interpretation import enrich_report
    enrich_report(out, directory, meta, inputs, rows, tasks, main_table, costs, pairs, cases)
    print("REPORT ready:", n, "pairs;", len(cases), "trace reviews")


if __name__ == "__main__":
    main()
