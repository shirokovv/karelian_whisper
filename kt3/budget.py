from kt2.src.common import csv_out, load, save

from .data import manifest, seconds, subset
from .prepare_dataset import ROOT


def record_timing(run, name, stage, metrics):
    save(run / "logs" / f"{name}-{stage}.timing.json", metrics)


def smoke_summary(run):
    names = ("B0", "B1", "E1", "E2", "E3", "E4")
    rows = [load(run / "completed" / f"{name}-dev.json") for name in names]
    for row in rows:
        row.pop("outputs", None)
    heads = [r["initial_head"] for r in rows if "initial_head" in r]
    if len(heads) != 2 or len(set(heads)) != 1:
        raise ValueError("CTC head initialization differs")
    histories = [load(run / "logs" / f"{name}.json") for name in names[2:]]
    if any([h["ids"] for h in hist] != [h["ids"] for h in histories[0]] for hist in histories):
        raise ValueError("Different training order")
    for row, history in zip(rows[2:], histories):
        row.update(
            updates=len(history),
            training_seconds=sum(x["seconds"] for x in history),
            peak_driver_mib=max(x["driver"] for x in history),
        )
    csv_out(run / "results" / "smoke.csv", rows)
    save(run / "results" / "smoke.json", rows)


def estimate(benchmark, smoke=None):
    cfg = load((smoke or benchmark) / "config.resolved.json")
    root = ROOT / cfg["dataset_id"]
    stats = load(root / "stats.json")
    names = ("B0", "B1", "E1", "E2", "E3", "E4")
    timing = {name: load(benchmark / f"{name}.summary.json") for name in names[2:]}
    inference = load(benchmark / "inference.json")
    if not inference and smoke:
        inference = load(smoke / "results" / "smoke.json")
    if not inference:
        raise ValueError("Run inference benchmark before estimating the budget")
    rtfs = {r["model"]: r["rtf"] for r in inference}
    dev_s = stats["dev"]["hours"] * 3600
    test_s = (stats["test"]["hours"] + stats["diagnostic"]["hours"]) * 3600
    steps = (stats["train"]["segments"] + 3) // 4
    margin = cfg["thermal_margin"]
    reserve = 5400
    dev = dev_s * sum(rtfs.values())
    test = test_s * sum(rtfs.values())
    out = dict(
        steps=steps,
        rtf=rtfs,
        dev_s=dev,
        test_diagnostic_s=test,
        margin=margin,
        reserve_s=reserve,
        training={name: steps * max(v["mean_s"], v["step_s"]) for name, v in timing.items()},
    )
    out["total_s"] = (dev + test + sum(out["training"].values())) * margin + reserve
    out["inference_only_s"] = (dev + test) * margin + reserve
    budget = cfg["night_seconds"] - out["inference_only_s"]
    per_step = sum(max(v["mean_s"], v["step_s"]) for v in timing.values()) * margin
    out["max_updates_each"] = max(0, int(budget / per_step))
    rows = manifest(root, "train")
    out["options"] = []
    for hours in (0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 10, 20.0718):
        chosen = subset(rows, hours, cfg["seed"])
        updates = (len(chosen) + 3) // 4
        out["options"].append(
            dict(
                hours=hours,
                actual_hours=sum(map(seconds, chosen)) / 3600,
                pairs=len(chosen),
                updates=updates,
                training_s=updates * per_step,
                all_s=out["inference_only_s"] + updates * per_step,
                with_baselines_precomputed_s=out["inference_only_s"]
                + updates * per_step
                - dev_s * margin * (rtfs["B0"] + rtfs["B1"]),
            )
        )
    out["per_model_hours"] = {
        name: (out["training"][name] + (dev_s + test_s) * rtfs[name]) * margin / 3600
        for name in names[2:]
    }
    out["estimate_kind"] = (
        "dev benchmark" if (benchmark / "inference.json").exists() else "six smoke units"
    )
    save(benchmark / "budget.json", out)
    return out
