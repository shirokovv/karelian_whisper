import csv
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlparse

from .common import (
    PREP,
    RATE,
    convert_audio,
    digest,
    load,
    log,
    normalize,
    read_audio,
    save,
    sha,
)

VERSION = "pcm16-afconvert-v2/split-v1"
DIALECTS = ("собственно карельское", "ливвиковское", "людиковское")


def read_text(path):
    for encoding in ("utf-8-sig", "utf-16", "cp1251"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeError:
            continue
    raise ValueError(f"Unknown encoding: {path}")


def speakers(row):
    raw = row["informants"].strip()
    if not raw:
        return []
    parts = re.split(r"\s*(?:;|\n|\|)\s*", raw)
    if str(row["text_id"]) == "3808":
        # В этой записи три биографии идут подряд.
        parts = re.split(r"\s+(?=[А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+,)", raw)
    keys = []
    for part in parts:
        name = part.split(",")[0].lower().replace("ё", "е")
        if len(name.split()) < 2:
            return []
        variants = re.findall(r"\(([^)]+)\)", name)
        name = re.sub(r"\([^)]*\)", "", name)
        words = re.findall(r"[^\W\d_]+", name)
        keys.append(digest(sorted(words))[:20])
        if len(words) >= 3:
            keys.extend(
                digest(sorted([alias, *words[1:]]))[:20]
                for alias in variants
                if re.fullmatch(r"[а-я-]+", alias)
            )
    return sorted(set(keys))


def inspect(row, audio, txt):
    ident = row["text_id"]
    source = next((d for d in DIALECTS if d in row["language"]), "вепсский")
    raw = row["transcript"]
    record = dict(
        id=ident,
        dialect=source,
        variety=row["dialect"],
        place=row["record_place"].split(",")[0].strip(),
        speaker_keys=speakers(row),
        reference=raw,
    )
    reasons = []
    if len(audio) != 1 or len(txt) != 1:
        reasons.append(f"ambiguous_or_missing audio={len(audio)} txt={len(txt)}")
    if len(txt) == 1:
        record.update(txt=str(txt[0]), txt_sha=sha(txt[0]))
        if " ".join(raw.split()) != " ".join(read_text(txt[0]).split()):
            reasons.append("transcript_disagrees")
    if not normalize(raw):
        reasons.append("empty_reference")
    if source not in DIALECTS:
        reasons.append("veps")
    if not record["speaker_keys"]:
        reasons.append("unidentified_speaker")
    if len(audio) == 1:
        path = audio[0]
        media_sha = sha(path)
        wav = PREP / "wav" / f"{media_sha}-pcm16-afconvert-v2.wav"
        record.update(audio=str(path), audio_sha=media_sha)
        try:
            if not wav.is_file():
                wav.parent.mkdir(parents=True, exist_ok=True)
                convert_audio(path, wav)
            samples = read_audio(wav)
            if not len(samples) or abs(samples).max() < 0.0001:
                raise ValueError("empty or silent input")
            frames = len(samples)
            record.update(wav=str(wav), frames=frames, duration=frames / RATE, pcm_sha=sha(wav))
        except (RuntimeError, OSError, ValueError) as exc:
            reasons.append(f"decode: {exc}")
    filename = Path(unquote(urlparse(row["audio_url"]).path)).stem
    parent = re.match(r"^(\d+)(?:_|$)", filename)
    record.update(parent=parent[1] if parent else filename.casefold() or ident, reasons=reasons)
    return record


def split_records(records, seed):
    parent = {}

    def root(item):
        parent.setdefault(item, item)
        while parent[item] != item:
            item = parent[item]
        return item

    known_keys = {}
    for r in records:
        tokens = [
            ("source", r["parent"]),
            ("pcm", r["pcm_sha"]),
            *[("speaker", s) for s in r["speaker_keys"]],
        ]
        if len(normalize(r["reference"]).split()) >= 15:
            tokens.append(("reference", digest(normalize(r["reference"]))))
        known_keys[r["id"]] = tokens
        for k in tokens:
            if k in parent:
                parent[root(r["id"])] = root(k)
            else:
                parent[k] = root(r["id"])
    groups = defaultdict(list)
    for r in records:
        groups[root(r["id"])].append(r)
    names = ("train", "dev", "test")
    ratios = (0.8, 0.1, 0.1)
    amounts = Counter()
    for r in records:
        amounts[r["dialect"]] += r["duration"]
    rng = random.Random(seed)
    best = (float("inf"), None)
    for attempt in range(300):
        order = sorted(
            groups.values(), key=lambda g: -sum(r["duration"] for r in g) * rng.uniform(0.65, 1.35)
        )
        totals = {s: Counter() for s in names}
        assignment = {s: [] for s in names}

        def cost(s, extra):
            a = totals[s]
            ratio = ratios[names.index(s)]
            overall = (sum(a.values()) + sum(extra.values())) / sum(amounts.values())
            return 4 * (overall - ratio) ** 2 + sum(
                ((a[d] + extra[d]) / n - ratio) ** 2 for d, n in amounts.items()
            )

        for group in order:
            durations = Counter()
            for r in group:
                durations[r["dialect"]] += r["duration"]
            s = min(names, key=lambda n: cost(n, durations) - cost(n, Counter()))
            assignment[s].extend(group)
            totals[s].update(durations)
        score = sum(cost(s, Counter()) + sum(totals[s][d] == 0 for d in amounts) for s in names)
        if score < best[0] and all(assignment.values()):
            best = score, assignment
    if best[1] is None:
        raise ValueError("Недостаточно независимых групп для train/dev/test")
    seen = {}
    for split, members in best[1].items():
        for r in members:
            for key in [r["id"], *known_keys[r["id"]]]:
                assert seen.setdefault(key, split) == split, (key, split)
            r["group"] = digest(root(r["id"]))[:16]
        members.sort(key=lambda row: int(row["id"]))
    return best[1]


def prepare(output, seed):
    inputs = Path("data/vepkar")
    index = defaultdict(list)
    metadata = []
    for p in sorted(inputs.rglob("*")):
        if not p.is_file() or any(part.startswith(".") or part == "__MACOSX" for part in p.parts):
            continue
        if p.name == "metadata.csv":
            metadata.append(p)
        m = re.match(r"^(\d+)", p.name)
        if m:
            suffix = p.suffix.lower()
            if suffix in {".mp3", ".wav", ".flac", ".ogg", ".txt"}:
                index[(str(int(m[1])), "txt" if suffix == ".txt" else "audio")].append(p)
    if len(metadata) != 1:
        raise ValueError("Expected one metadata.csv")
    rows = list(csv.DictReader(read_text(metadata[0]).splitlines(keepends=True)))
    for row in rows:
        row["text_id"] = str(int(row["text_id"]))
    ids = Counter(r["text_id"] for r in rows)

    def work(row):
        ident = row["text_id"]
        audio, txt = index[ident, "audio"], index[ident, "txt"]
        key = digest([VERSION, row, [(str(p), sha(p)) for p in audio + txt]])
        cached = PREP / "audit_cache" / f"{key}.json"
        result = load(cached)
        if not result or ("wav" in result and not Path(result["wav"]).is_file()):
            result = inspect(row, audio, txt)
            save(cached, result)
        if ids[ident] > 1:
            result["reasons"].append("duplicate_id")
        return result

    with ThreadPoolExecutor(max_workers=5) as pool:
        records = list(pool.map(work, rows))
    eligible = [r for r in records if not r["reasons"]]
    if not eligible:
        save(output / "source_audit.json", records)
        raise ValueError("No eligible recordings after the input audit")
    assignments = split_records(eligible, seed)
    seen_pcm = set()
    for split in assignments:
        keep = []
        for r in assignments[split]:
            if r["pcm_sha"] in seen_pcm:
                r["reasons"].append("duplicate_pcm")
            else:
                seen_pcm.add(r["pcm_sha"])
                keep.append(r)
        assignments[split] = keep
    if not all(assignments.values()):
        raise ValueError("Empty split after deduplication")
    stats = {}
    for split, members in assignments.items():
        stats[split] = {
            "records": len(members),
            "hours": sum(r["duration"] for r in members) / 3600,
            "short_hours": sum(r["duration"] for r in members if r["duration"] <= 30) / 3600,
            "groups": len({r["group"] for r in members}),
            "dialects": {
                d: {
                    "records": sum(r["dialect"] == d for r in members),
                    "hours": sum(r["duration"] for r in members if r["dialect"] == d) / 3600,
                }
                for d in DIALECTS
            },
        }
        path = output / f"{split}.json"
        assert load(path, members) == members, f"Manifests changed: {path}"
        save(path, members)
    audit = dict(
        version=VERSION,
        seed=seed,
        metadata_sha=sha(metadata[0]),
        records=len(records),
        files={k: sum(len(v) for (_, kind), v in index.items() if kind == k) for k in ("audio", "txt")},
        unlinked=[str(p) for (ident, _), v in index.items() if ident not in ids for p in v],
        hashes={s: sha(output / f"{s}.json") for s in assignments},
        hours=sum(r.get("duration", 0) for r in records) / 3600,
        unknown_speaker=sum(not r["speaker_keys"] for r in records),
        exclusions=Counter(reason for r in records for reason in r["reasons"]),
        split=stats,
        by_dialect={
            d: {
                "records": sum(r["dialect"] == d for r in records),
                "hours": sum(r.get("duration", 0) for r in records if r["dialect"] == d) / 3600,
            }
            for d in (*DIALECTS, "вепсский")
        },
    )
    save(output / "source_audit.json", records)
    save(output / "audit.json", audit)
    log(f"Audit {audit}")
    return assignments, audit


if __name__ == "__main__":
    prepare(PREP / "manifests", 42)
