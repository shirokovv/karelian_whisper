import time
from pathlib import Path

import jiwer
from tqdm import tqdm

from .common import RATE, digest, load, log, normalize, read_audio, save, sha
from .models import DEVICE, chunks_for, decode, memory, param_counts, sync


def distances(ref, hyp):
    words = jiwer.process_words(ref, hyp)
    chars = jiwer.process_characters(ref.replace(" ", ""), hyp.replace(" ", ""))
    return dict(
        S=words.substitutions,
        D=words.deletions,
        I=words.insertions,
        n_words=len(ref.split()),
        char_edits=chars.substitutions + chars.deletions + chars.insertions,
        n_chars=len(ref.replace(" ", "")),
    )


def aggregate(rows):
    keys = ("S", "D", "I", "n_words", "char_edits", "n_chars")
    totals = {key: sum(r[key] for r in rows) for key in keys}
    words, chars = totals["n_words"], totals["n_chars"]
    return dict(
        totals,
        WER=sum(totals[k] for k in ("S", "D", "I")) / words if words else None,
        CER=totals["char_edits"] / chars if chars else None,
        n_records=len(rows),
        duration_hours=sum(r["duration"] for r in rows) / 3600,
    )


def evaluate(
    model, processor, records, output, name, split, cfg, adapter=None, device=DEVICE, stop=None
):
    identity = {
        "records": digest(records),
        "config": digest(cfg),
        "model": name,
        "device": device,
        "adapter": sha(Path(adapter) / "adapter_model.safetensors") if adapter else None,
    }
    directory = output / name / split
    old = load(directory / "identity.json")
    if old is not None and old != identity:
        raise ValueError(f"Evaluation cache mismatch: {directory}")
    save(directory / "identity.json", identity)
    model.eval()
    rows = []
    for record in tqdm(records, desc=f"{name} {split}", mininterval=15):
        key = record["id"]
        path = directory / f"{key}.json"
        result = load(path)
        if (
            result
            and result.get("id") == key
            and result.get("identity") == digest(identity)
            and "chunks" in result
        ):
            rows.append(result)
            continue
        if stop and stop():
            raise InterruptedError("Evaluation interrupted")
        audio = read_audio(record["wav"])
        boundaries = chunks_for(audio, cfg["window_seconds"])
        t0 = time.monotonic()
        chunks = []
        batch_size = 2 if name != "B1" else 1
        for i in range(0, len(boundaries), batch_size):
            group = boundaries[i : i + batch_size]
            values = decode(model, processor, [audio[a:b] for a, b in group], name, device)
            if len(values) != len(group):
                raise ValueError("Missing inference chunks")
            chunks.extend(
                dict(start=a / RATE, end=b / RATE, text=value.strip())
                for (a, b), value in zip(group, values)
            )
        sync(device)
        raw = " ".join(c["text"] for c in chunks).strip()
        ref, hyp = normalize(record["reference"]), normalize(raw)
        result = dict(
            id=key,
            identity=digest(identity),
            dialect=record["dialect"],
            place=record["place"],
            duration=record["duration"],
            reference=record["reference"],
            prediction=raw,
            reference_norm=ref,
            prediction_norm=hyp,
            chunks=chunks,
            time_seconds=time.monotonic() - t0,
            **distances(ref, hyp),
            **memory(device),
        )
        save(path, result)
        rows.append(result)
        log(
            f"{name} {split} {len(rows)}/{len(records)} id={key} audio={record['duration']:.0f}s infer={result['time_seconds']:.2f}s"
        )
    metrics = dict(
        model=name,
        split=split,
        coverage=len(rows) / len(records),
        records_expected=len(records),
        inference_time=sum(r["time_seconds"] for r in rows),
        device=device,
        **aggregate(rows),
        **param_counts(model, name == "E1"),
    )
    metrics["rss_peak_mib"] = max(r["rss_peak_mib"] for r in rows)
    values = [r["mps_sampled_mib"] for r in rows if r["mps_sampled_mib"] is not None]
    metrics["mps_sampled_mib"] = max(values, default=None)
    save(directory / "metrics.json", metrics)
    return metrics


def saved_metrics(output, model, split):
    return load(output / model / split / "metrics.json")
