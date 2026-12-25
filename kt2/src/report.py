import random
import unicodedata
from collections import Counter, defaultdict

import jiwer

from .common import atomic, csv_out, load, save
from .evaluate import aggregate


def report(run, output, predictions, splits, audit, cfg, baseline, metrics, failure=None):
    train = load(run / "training_complete.json", {})
    for m in metrics:
        m["training_time"] = train.get("seconds") if m["model"] == "E1" else 0
    csv_out(output / "metrics.csv", metrics)
    save(output / "dataset_stats.json", audit)
    index = {}
    all_rows = []
    import json

    for folder in sorted(predictions.glob("*/*")):
        if not folder.is_dir():
            continue
        model, split = folder.parts[-2:]
        by_id = {r["id"]: r for r in splits.get(split, [])}
        data = []
        for path in sorted(folder.glob("*.json")):
            row = load(path)
            if not row or row.get("id") not in by_id:
                continue
            data.append(dict(row, model=model, split=split))
        all_rows.extend(data)
        if split == "test":
            index[model] = {r["id"]: r for r in data}
    atomic(
        output / "predictions.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows)
    )
    groups = []
    for model, records in index.items():
        for field in ("dialect", "place"):
            values = defaultdict(list)
            for row in records.values():
                if row[field]:
                    values[row[field]].append(row)
            for name, rows in sorted(values.items()):
                stats = aggregate(rows)
                groups.append(
                    dict(
                        model=model,
                        group=field,
                        value=name,
                        **stats,
                        small_group=stats["n_records"] < 5 or stats["n_words"] < 500,
                    )
                )
    csv_out(output / "subgroup_metrics.csv", groups)
    test = {r["model"]: r for r in metrics if r["split"] == "test"}
    complete = set(test) == {"B0", "B1", "E1"} and all(r["coverage"] == 1 for r in test.values())
    score = None
    if complete and test[baseline]["WER"] > 0:
        pp = (test[baseline]["WER"] - test["E1"]["WER"]) * 100
        score = pp / test[baseline]["WER"]
        conclusion = f"Относительное снижение WER {score:.2f}%, разность {pp:.2f} п. п. H1 {'поддержана' if score >= 10 else 'не поддержана'} на данном пилоте."
    elif complete:
        conclusion = "У выбранного baseline WER равен нулю. Относительное снижение не определено."
    else:
        conclusion = "Полная проверка H1 ожидает результатов всех трёх моделей на фиксированном test."
    save(
        output / "hypothesis.json",
        dict(selected_on_dev=baseline, complete=complete, relative_reduction_percent=score),
    )
    models = [m for m in ("B0", "B1", "E1") if m in index]
    ids = set.intersection(*(set(index[m]) for m in models)) if models else set()
    error_samples, frequency = [], Counter()
    seed = cfg["seed"]
    chosen = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(chosen)
    if baseline in models and "E1" in models:
        order = {1: [], -1: [], 0: []}
        for k in chosen:
            change = sum(index[baseline][k][s] - index["E1"][k][s] for s in ("S", "D", "I"))
            order[(change > 0) - (change < 0)].append(k)
        from itertools import zip_longest

        chosen = [key for items in zip_longest(*order.values()) for key in items if key]
    bare = lambda x: "".join(c for c in unicodedata.normalize("NFD", x) if not unicodedata.combining(c))
    for key in sorted(ids):
        for model in models:
            row = index[model][key]
            aligned = jiwer.process_words(row["reference_norm"], row["prediction_norm"])
            ref, hyp = aligned.references[0], aligned.hypotheses[0]
            for chunk in aligned.alignments[0]:
                a, b = (
                    ref[chunk.ref_start_idx : chunk.ref_end_idx],
                    hyp[chunk.hyp_start_idx : chunk.hyp_end_idx],
                )
                if chunk.type == "substitute":
                    for x, y in zip(a, b):
                        tag = (
                            "диакритика"
                            if bare(x) == bare(y)
                            else "похожая основа"
                            if min(len(x), len(y)) >= 5 and x[:-2] == y[:-2]
                            else "прочее"
                        )
                        frequency[model, "замена", x, y, tag] += 1
                elif chunk.type == "delete":
                    for word in a:
                        frequency[model, "пропуск", word, "", ""] += 1
                elif chunk.type == "insert":
                    for word in b:
                        frequency[model, "вставка", "", word, ""] += 1
                if chunk.type != "equal":
                    for word in b:
                        if any("CYRILLIC" in unicodedata.name(c, "") for c in word):
                            frequency[
                                model, "кириллица", "", word, "кандидат на переключение языка"
                            ] += 1
    for key in chosen[:20]:
        first = index[models[0]][key]
        row = dict(id=key, dialect=first["dialect"], reference=first["reference"])
        for model in models:
            entry = index[model][key]
            row[model] = entry["prediction"]
            row.update({f"{model}_{k}": entry[k] for k in ("S", "D", "I")})
            row[f"{model}_WER"] = sum(entry[k] for k in ("S", "D", "I")) / entry["n_words"]
            row[f"{model}_CER"] = entry["char_edits"] / entry["n_chars"]
        error_samples.append(row)
    csv_out(output / "errors.csv", error_samples)
    freq_rows = [
        dict(model=m, operation=k, reference=a, prediction=b, heuristic=t, count=n)
        for (m, k, a, b, t), n in frequency.most_common()
    ]
    csv_out(output / "error_frequencies.csv", freq_rows)
    table = [
        "| Модель | Split | WER | CER | S/D/I | Записи | Время вывода |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in metrics:
        table.append(
            f"| {r['model']} | {r['split']} | {r['WER']:.2%} | {r['CER']:.2%} | {r['S']}/{r['D']}/{r['I']} | {r['n_records']}/{r['records_expected']} | {r['inference_time'] / 60:.1f} мин |"
        )
    split_table = ["| Split | Записи | Часы | Независимые группы |", "|---|---:|---:|---:|"]
    for s, r in audit["split"].items():
        split_table.append(f"| {s} | {r['records']} | {r['hours']:.2f} | {r['groups']} |")
    pairs = load(run / "manifests" / "train_pairs_resolved.json", [])
    hours = sum(s["end"] - s["start"] for s in pairs) / 16000 / 3600
    best = train.get("best") or {}
    picks = []
    for m in models:
        selected = [r for r in freq_rows if r["model"] == m and r["reference"] != r["prediction"]][:5]
        if selected:
            picks.append(
                f"- {m}. "
                + ", ".join(
                    f"{r['operation']} «{r['reference']}» → «{r['prediction']}» ({r['count']})"
                    for r in selected
                )
            )
    findings = "\n".join(picks) or "Сопоставимые ошибки появятся после оценки test."
    body = f"""# КТ2. VepKar

В обучении {len(pairs)} пар, {hours:.2f} ч. Whisper small с LoRA, ранг 16, {cfg["epochs"]} эпох.
Лучший шаг E1 — {best.get("global_step", "—")}. Бейзлайн по dev — {baseline or "—"}.

{chr(10).join(split_table)}

{chr(10).join(table)}

{conclusion}

## Частые ошибки

{findings}
"""
    if failure:
        body += f"\nСтатус — {failure}\n"
    atomic(output / "report.md", body)
    graphs(output, test, load(run / "training_history.json", []), load(run / "validation.json", []))


def graphs(output, test, history, validation):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if test:
        fig, ax = plt.subplots(figsize=(7, 4))
        names = list(test)
        for offset, metric in ((-0.18, "WER"), (0.18, "CER")):
            ax.bar(
                [i + offset for i in range(len(names))],
                [test[n][metric] * 100 for n in names],
                0.35,
                label=metric,
            )
        ax.set(
            xticks=range(len(names)),
            xticklabels=names,
            ylabel="Доля ошибок, %",
            title="Тестовая выборка",
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "comparison.png", dpi=160)
        plt.close(fig)
    if history:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot([x["step"] for x in history], [x["loss"] for x in history], color="#185a89")
        ax.set(xlabel="Шаг оптимизатора", ylabel="Потери при обучении")
        if validation:
            dev = ax.twinx()
            dev.plot(
                [x["global_step"] for x in validation],
                [x["WER"] * 100 for x in validation],
                color="#b63d24",
                marker="o",
            )
            dev.set_ylabel("Dev WER (%)")
        fig.tight_layout()
        fig.savefig(output / "training_curves.png", dpi=160)
        plt.close(fig)
