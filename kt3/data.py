import random
from collections import defaultdict

from kt2.src.common import RATE, load, read_audio, sha

from .prepare_dataset import read_jsonl


def seconds(row):
    return (row["end_sample"] - row["start_sample"]) / RATE


def waveform(row):
    audio = read_audio(row["wav_path"], row["start_sample"], row["end_sample"])
    if len(audio) != row["end_sample"] - row["start_sample"]:
        raise ValueError("Truncated audio: " + row["segment_id"])
    return audio


def manifest(folder, split):
    path = folder / f"{split}.jsonl"
    if sha(path) != load(folder / "hashes.json")[path.name]:
        raise ValueError(f"Manifest changed: {path}")
    rows = read_jsonl(path)
    if len({r["segment_id"] for r in rows}) != len(rows) or any(r["split"] != split for r in rows):
        raise ValueError(f"Incorrect coverage: {path}")
    return rows


def smoke_rows(rows):
    places = ("Salmi", "Suistamo", "Suojarvi")
    if rows[0]["split"] == "dev":
        chosen = []
        for place in places:
            part = [r for r in rows if r["locality"] == place]
            chosen.extend(min(part, key=lambda r: abs(seconds(r) - s)) for s in (3, 12))
        return chosen
    chosen = []
    for place in (*places, "vepkar"):
        part = [r for r in rows if r["locality"] == place or r["source"] == place]
        for s in (1, 3, 5, 7, 10, 14, 18, 24):
            row = min(part, key=lambda r: abs(seconds(r) - s))
            chosen.append(row)
            part.remove(row)
    return chosen


def subset(rows, hours, seed):
    if not hours:
        return list(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["locality"] if r["source"] == "finka" else "vepkar"].append(r)
    rng = random.Random(seed)
    result = []
    ratio = hours * 3600 / sum(map(seconds, rows))
    for part in groups.values():
        rng.shuffle(part)
        target = sum(map(seconds, part)) * ratio
        for row in part:
            result.append(row)
            target -= seconds(row)
            if target <= 0:
                break
    return result


def batches(rows, seed, epoch):
    rng = random.Random(seed + epoch)
    rows = list(rows)
    rng.shuffle(rows)
    groups = []
    for start in range(0, len(rows), 64):
        block = sorted(rows[start : start + 64], key=seconds)
        groups.extend(block[i : i + 4] for i in range(0, len(block), 4))
    rng.shuffle(groups)
    return groups


def benchmark_rows(rows, seed, per_decile=24):
    ordered = sorted(rows, key=seconds)
    rng = random.Random(seed)
    chosen = []
    for i in range(10):
        part = ordered[i * len(rows) // 10 : (i + 1) * len(rows) // 10]
        chosen.extend(rng.sample(part, per_decile))
    return chosen
