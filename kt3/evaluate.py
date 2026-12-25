import time

import numpy as np
import torch

from kt2.src.common import digest, load, log, save
from kt2.src.evaluate import aggregate, distances
from kt2.src.models import chunks_for, decode, sync

from . import h1, h2, h3
from .data import seconds, waveform
from .prepare_dataset import normalize
from .train import memory


def result(row, windows, elapsed):
    raw = " ".join(w["text"] for w in windows).strip()
    ref = row["normalized_text"]
    hyp = normalize(raw, row["source"])
    if not ref:
        raise ValueError("Empty reference")
    return dict(
        **row,
        reference_raw=row["raw_text"],
        reference_norm=ref,
        prediction_raw=raw,
        prediction_norm=hyp,
        windows=windows,
        duration=seconds(row),
        infer_s=elapsed,
        **distances(ref, hyp),
    )


def cached(path, identity):
    item = load(path)
    if not item or item.get("identity") != identity or digest(item.get("row")) != item.get("checksum"):
        return None
    return item["row"]


@torch.inference_mode()
def evaluate(name, model, processor, rows, folder, cfg, identity, stop, progress):
    model.eval()
    signature = digest([identity, cfg, name, [r["segment_id"] for r in rows]])
    paths = {r["segment_id"]: folder / (r["segment_id"] + ".json") for r in rows}
    results = {}
    ordered = sorted(rows, key=seconds)
    batch = cfg["decode_batch"]
    for start in range(0, len(ordered), batch):
        group = ordered[start : start + batch]
        keys = [r["segment_id"] for r in group]
        saved = [cached(paths[key], signature) for key in keys]
        if all(item and item["segment_id"] == key for key, item in zip(keys, saved)):
            results.update(zip(keys, saved))
            continue
        if stop():
            raise InterruptedError("Evaluation paused")
        sync()
        t = time.monotonic()
        audios = []
        ranges = []
        for row in group:
            audio = waveform(row)
            spans = chunks_for(audio, cfg["window_seconds"])
            ranges.append(spans)
            audios.extend(audio[a:b] for a, b in spans)
        predictions = []
        for j in range(0, len(audios), batch):
            part = audios[j : j + batch]
            if name in ("E3", "E4"):
                predictions.extend(model.decode(part))
            else:
                predictions.extend(decode(model, processor, part, name))
        sync()
        elapsed = time.monotonic() - t
        if len(predictions) != len(audios):
            raise ValueError("Incomplete decoder output")
        offset = 0
        for row, spans in zip(group, ranges):
            windows = []
            for a, b in spans:
                windows.append(
                    dict(
                        start_sample=a + row["start_sample"],
                        end_sample=b + row["start_sample"],
                        text=predictions[offset].strip(),
                    )
                )
                offset += 1
            key = row["segment_id"]
            out = result(row, windows, elapsed * seconds(row) / sum(map(seconds, group)))
            results[key] = out
            save(paths[key], dict(identity=signature, checksum=digest(out), row=out))
        progress(name, folder.name, len(results), len(rows))
        if cfg.get("mode") == "full" and len(results) < len(rows):
            if torch.mps.driver_allocated_memory() > 0.85 * torch.mps.recommended_max_memory():
                torch.mps.empty_cache()
                if torch.mps.driver_allocated_memory() > 0.85 * torch.mps.recommended_max_memory():
                    log(f"{name} refreshing MPS worker during {folder.name} at {len(results)} units")
                    raise SystemExit(75)
    if results.keys() != paths.keys():
        raise ValueError("Incomplete evaluation")
    values = [results[r["segment_id"]] for r in rows]
    primary = [r for r in values if r["source"] == "finka"]
    metrics = aggregate(primary or values)
    metrics.update(
        coverage=1,
        count=len(values),
        inference_s=sum(r["infer_s"] for r in values),
        audio_s=sum(r["duration"] for r in values),
        model=name,
        **memory(),
    )
    metrics["rtf"] = metrics["inference_s"] / metrics["audio_s"]
    save(folder / "metrics.json", metrics)
    log(
        f"{name} {folder.name} {len(values)} WER={metrics['WER']:.4f} CER={metrics['CER']:.4f} RTF={metrics['rtf']:.3f}"
    )
    return metrics


def compare(results, dev, params):
    baseline = h1.select(dev, ["B0", "B1"])
    adapted = h1.select(dev, ["E1", "E2", "E3", "E4"])
    keys = list(results)
    reference = [(r["segment_id"], r["group_id"], r["n_words"]) for r in results[keys[0]]]
    for rows in results.values():
        if [(r["segment_id"], r["group_id"], r["n_words"]) for r in rows] != reference:
            raise ValueError("Unpaired predictions")
    groups = sorted({r["group_id"] for r in results[keys[0]]})
    errors = []
    for name in keys:
        summaries = [aggregate([r for r in results[name] if r["group_id"] == group]) for group in groups]
        errors.append([s["S"] + s["D"] + s["I"] for s in summaries])
    denominators = np.array(
        [sum(r["n_words"] for r in results[keys[0]] if r["group_id"] == g) for g in groups]
    )

    def rates(counts):
        return dict(zip(keys, ((np.array(errors) @ counts) / (denominators @ counts)).tolist()))

    wer = rates(np.ones(len(groups)))
    outcome = dict(
        H1=h1.hypothesis(wer, baseline, adapted), H2=h2.hypothesis(wer), H3=h3.hypothesis(wer, params)
    )
    formulas = dict(
        H1=lambda w: h1.improvement(w[baseline], w["E1"]), H2=h2.difference, H3=h3.difference
    )
    rng = np.random.default_rng(42)
    samples = [
        rates(np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups)))
        for _ in range(2000)
    ]
    for key, formula in formulas.items():
        values = [formula(w) for w in samples]
        interval = np.percentile(values, [2.5, 97.5]).tolist() if None not in values else None
        outcome[key]["ci95"] = interval
        outcome[key]["leave_one_out"] = (
            {g: formula(rates(np.arange(len(groups)) != i)) for i, g in enumerate(groups)}
            if len(groups) > 1
            else {}
        )
    outcome["H3"]["upper_below_2"] = outcome["H3"]["ci95"][1] < 2
    return outcome
