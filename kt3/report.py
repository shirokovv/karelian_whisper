import time
from collections import Counter, defaultdict

import jiwer

from kt2.src.common import atomic, csv_out, load, log, save, sha
from kt2.src.evaluate import aggregate

from .evaluate import compare, evaluate
from .run_all import rows_for


def predictions(folder, rows):
    result = []
    for r in rows:
        item = load(folder / (r["segment_id"] + ".json"))
        from kt2.src.common import digest

        if (
            not item
            or item["checksum"] != digest(item["row"])
            or item["row"]["segment_id"] != r["segment_id"]
        ):
            raise ValueError(f"Invalid predictions: {folder}")
        result.append(item["row"])
    return result


def errors(rows, name):
    counts = Counter()
    examples = []
    for r in rows:
        ref, hyp = r["reference_norm"], r["prediction_norm"]
        aligned = jiwer.process_words(ref, hyp)
        for chunk in aligned.alignments[0]:
            if chunk.type == "equal":
                continue
            a = " ".join(aligned.references[0][chunk.ref_start_idx : chunk.ref_end_idx])
            b = " ".join(aligned.hypotheses[0][chunk.hyp_start_idx : chunk.hyp_end_idx])
            counts[chunk.type, a, b] += 1
        words = hyp.split()
        repeated = any(words[i : i + 4] == words[i + 4 : i + 8] for i in range(len(words) - 7))
        examples.append(
            dict(
                model=name,
                segment=r["segment_id"],
                record=r["record_id"],
                place=r["locality"],
                start_s=r["start_sample"] / 16000,
                end_s=r["end_sample"] / 16000,
                ref=ref,
                pred=hyp,
                repeat_4=repeated,
                windows=len(r["windows"]),
                **{k: r[k] for k in ("S", "D", "I", "n_words", "char_edits")},
            )
        )
    return examples, [
        dict(model=name, kind=k, ref=a, pred=b, count=n) for (k, a, b), n in counts.most_common()
    ]


def subgroup(rows, name, split):
    buckets = defaultdict(list)
    for r in rows:
        buckets["source", r["source"]].append(r)
        buckets["group", r["group_id"]].append(r)
        if r["source"] == "finka":
            buckets["locality", r["locality"]].append(r)
        else:
            buckets["dialect", r["dialect"]].append(r)
    return [
        dict(
            model=name,
            split=split,
            level=k,
            group=g,
            records=len({r["record_id"] for r in part}),
            speakers=len({r["speaker_id"] for r in part}),
            **aggregate(part),
        )
        for (k, g), part in buckets.items()
    ]


def charts(out, metrics, histories):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    def finish(fig, filename):
        fig.tight_layout()
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots()
    for name, rows in histories.items():
        ax.plot([r["step"] for r in rows], [r["loss"] for r in rows], label=name, alpha=0.7)
    ax.set(xlabel="Шаг оптимизатора", ylabel="Потери при обучении")
    ax.legend()
    finish(fig, "training_curves.png")
    test = [r for r in metrics if r["split"] == "test"]
    for labels, file, scale in [
        (("WER", "CER"), "wer_cer.png", 100),
        (("S", "D", "I"), "errors_by_type.png", 1),
    ]:
        fig, ax = plt.subplots()
        width = 0.8 / len(labels)
        for i, key in enumerate(labels):
            ax.bar(
                [n + i * width for n in range(len(test))],
                [r[key] * scale for r in test],
                width,
                label=key,
            )
        ax.set_xticks(
            [n + 0.5 * (len(labels) - 1) * width for n in range(len(test))], [r["model"] for r in test]
        )
        ax.set_ylabel("%" if scale == 100 else "Число ошибок")
        ax.legend()
        finish(fig, file)


def track(run, metrics, histories):
    try:
        import os

        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        import mlflow

        mlflow.set_tracking_uri((run / "mlruns").absolute().as_uri())
        mlflow.set_experiment("KT3")
        for row in metrics:
            name = row["model"]
            with mlflow.start_run(run_name=f"{name}-{row['split']}"):
                mlflow.log_params(
                    dict(
                        dataset=load(run / "config.resolved.json")["dataset_id"],
                        model=name,
                        split=row["split"],
                        trainable_params=row["trainable_params"],
                    )
                )
                mlflow.log_metrics({key: row[key] for key in ("WER", "CER", "rtf")})
                if row["split"] == "dev":
                    for event in histories.get(name, []):
                        mlflow.log_metric("loss", event["loss"], step=event["step"])
    except Exception as exc:
        log(f"MLflow unavailable: {exc}")


def build(run, models, cfg, output=None):
    out = output or run / "results"
    dev = {n: load(run / "completed" / f"{n}-dev.json") for n in models}
    params = {n: dev[n]["trainable_params"] for n in models}
    histories = {n: load(run / "logs" / f"{n}.json") for n in models[2:]}
    metrics, groups, examples, frequency, timings = [], [], [], [], []
    test = {}
    for split in ("dev", "test", "diagnostic"):
        rows = rows_for(cfg, split)
        for name in models:
            folder = run / "predictions" / name
            key = f"dev-{dev[name]['step']:07d}" if name in histories and split == "dev" else split
            pred = predictions(folder / key, rows)
            if split == "test":
                test[name] = pred
                ex, counts = errors(pred, name)
                examples.extend(ex)
                frequency.extend(counts)
            groups.extend(subgroup(pred, name, split))
            main = [r for r in pred if r["source"] == "finka"] or pred
            metrics.append(
                dict(
                    model=name,
                    split=split,
                    trainable_params=params[name],
                    **aggregate(main),
                    rtf=sum(r["infer_s"] for r in pred) / sum(r["duration"] for r in pred),
                )
            )
            timing = load(run / "completed" / f"{name}-{split}.json")
            timing.pop("outputs", None)
            timings.append(timing)
    hypotheses = compare(test, dev, params)
    for name, hist in histories.items():
        timings.append(
            dict(
                model=name,
                split="train",
                elapsed_s=sum(r["seconds"] for r in hist),
                steps=len(hist),
                driver=max(r["driver"] for r in hist),
                rss=max(r["rss"] for r in hist),
            )
        )
    for key, rows in (
        ("metrics", metrics),
        ("subgroup_metrics", groups),
        ("errors", examples),
        ("error_frequencies", frequency),
        ("timings", timings),
    ):
        csv_out(out / f"{key}.csv", rows)
    save(out / "hypotheses.json", hypotheses)
    charts(out, metrics, histories)
    lines = [
        "# КТ3",
        "",
        f"Набор {cfg['dataset_id']}. Обучение на {len(rows_for(cfg, 'train'))} парах.",
        "",
        "| Модель | WER test | CER test | Обучаемые параметры |",
        "|---|---:|---:|---:|",
    ]
    for row in metrics:
        if row["split"] == "test":
            lines.append(
                f"| {row['model']} | {row['WER']:.2%} | {row['CER']:.2%} | {row['trainable_params']} |"
            )
    for name, h in hypotheses.items():
        value = h.get("delta_pp", h.get("relative_percent"))
        verdict = {True: "порог выполнен", False: "порог не выполнен", None: "не определено"}[
            h["supported"]
        ]
        unit = "%" if name == "H1" else " п. п."
        estimate = "—" if value is None else f"{value:.2f}{unit}"
        ci = h["ci95"]
        interval = f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "—"
        lines.extend(["", f"**{name}** — {verdict}. {estimate}, интервал 95% {interval}."])
    atomic(out / "presentation_summary.md", "\n".join(lines) + "\n")
    lines.extend(
        [
            "",
            "H1 сравнивает E1 с выбранным на dev baseline. H2 измеряет E4 минус E3. H3 измеряет E1 минус E2.",
            "Интервалы получены парным bootstrap по группам. Подробные результаты в hypotheses.json и subgroup_metrics.csv.",
        ]
    )
    atomic(out / "report.md", "\n".join(lines) + "\n")
    track(run, metrics, histories)


def reevaluate(run, cfg, models):
    from kt2.src.models import clean

    from .prepare_dataset import ROOT
    from .train import create, restore

    if cfg["mode"] != "full" or not load(run / "selection.json"):
        raise ValueError("Only a full run with a frozen selection may be evaluated")
    out = run / "reevaluations" / time.strftime("%Y%m%d-%H%M%S")
    for name in models:
        model, processor = create(name, cfg, load(ROOT / cfg["dataset_id"] / "vocab.json"))
        identity = name
        if name.startswith("E"):
            identity = load(run / "best" / name / "metrics.json")["weight_hash"]
            path = run / "best" / name / f"{identity}.safetensors"
            if sha(path) != identity:
                raise ValueError("Corrupt weights")
            restore(model, name, path)
        for split in ("dev", "test", "diagnostic"):
            evaluate(
                name,
                model,
                processor,
                rows_for(cfg, split),
                out / name / split,
                cfg,
                identity,
                lambda: False,
                lambda *args: None,
            )
        del model, processor
        clean()
