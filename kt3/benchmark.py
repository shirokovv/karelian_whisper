import argparse
import statistics
from pathlib import Path

import torch
from transformers import get_linear_schedule_with_warmup

from kt2.src.common import load, log, save

from .data import batches, benchmark_rows, manifest
from .prepare_dataset import ROOT
from .train import create, optimizer_for, update


def benchmark(name, cfg, root):
    folder = ROOT / cfg["dataset_id"]
    path = root / f"{name}.json"
    history = load(path, [])
    if len(history) == 60:
        save(root / f"{name}.summary.json", summary(history))
        return
    rows = benchmark_rows(manifest(folder, "train"), cfg["seed"])
    groups = batches(rows, cfg["seed"], 0)
    model, processor = create(name, cfg, load(folder / "vocab.json"))
    optimizer = optimizer_for(model, name)
    scheduler = get_linear_schedule_with_warmup(optimizer, 3, len(groups))
    history = []
    for i, group in enumerate(groups):
        event = update(
            model, processor, name, group, cfg["micro_batch"], optimizer, scheduler, i >= 6, i in (1, 6)
        )
        event.update(step=i + 1, ids=[r["segment_id"] for r in group])
        history.append(event)
        save(path, history)
        log(
            f"{name} benchmark {i + 1}/{len(groups)} {event['seconds']:.2f}s loss={event['loss']:.4f} driver={event['driver']} MiB"
        )
        if event["driver"] > 14000:
            torch.mps.empty_cache()
    save(root / f"{name}.summary.json", summary(history))


def summary(history):
    steady = history[10:]
    by_length = {}
    for label, low, high in (("short", 0, 4), ("medium", 4, 10), ("long", 10, float("inf"))):
        times = [x["seconds"] for x in steady if low <= x["audio_seconds"] / 4 < high]
        if times:
            by_length[label] = {"count": len(times), "median_seconds": statistics.median(times)}
    return dict(
        by_length=by_length,
        steps=len(steady),
        audio_s=sum(r["audio_seconds"] for r in history),
        step_s=statistics.median(r["seconds"] for r in steady),
        mean_s=statistics.mean(r["seconds"] for r in steady),
        first_s=history[0]["seconds"],
        last10_s=statistics.median(r["seconds"] for r in history[-10:]),
        peak_driver_mib=max(r["driver"] for r in history),
        peak_rss_mib=max(r["rss"] for r in history),
        peak_swap_mib=max(r["swap"] for r in history),
    )


def inference(name, cfg, root, smoke):
    from .evaluate import evaluate
    from .train import restore

    folder = ROOT / cfg["dataset_id"]
    rows = [r for r in manifest(folder, "dev") if r["source"] == "finka"]
    rows = benchmark_rows(rows, cfg["seed"], per_decile=8)
    model, processor = create(name, cfg, load(folder / "vocab.json"))
    identity = name
    if name.startswith("E") and smoke:
        best = smoke / "best" / name
        identity = load(best / "metrics.json")["weight_hash"]
        restore(model, name, best / f"{identity}.safetensors")

    def progress(name, split, count, total):
        log(f"{name} dev benchmark {count}/{total}")

    metrics = evaluate(
        name, model, processor, rows, root / "dev" / name, cfg, identity, lambda: False, progress
    )
    save(root / f"{name}.inference.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["B0", "B1", "E1", "E2", "E3", "E4"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--inference", action="store_true")
    parser.add_argument("--smoke", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required")
    cfg = load(Path("kt3/config.json"))
    resolved = load(args.root / "config.resolved.json")
    cfg["dataset_id"] = (resolved or load(ROOT / "latest.json"))["dataset_id"]
    if args.inference:
        inference(args.name, cfg, args.root, args.smoke)
    else:
        benchmark(args.name, cfg, args.root)
