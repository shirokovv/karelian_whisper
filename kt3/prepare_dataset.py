import argparse
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import soundfile as sf

from kt2.src.common import (
    RATE,
    atomic,
    convert_audio,
    csv_out,
    digest,
    load,
    log,
    save,
    sha,
    unannotate,
)
from kt2.src.prepare import prepare as prepare_vepkar

ROOT = Path("prepared/kt3")
FINKA = Path("data/finka")
VEPKAR = Path("data/vepkar")
SEED = 42
SPLITS = ("train", "dev", "test", "diagnostic")
VERSION = "kt3-1"
RULES = {
    "seed": SEED,
    "target": [0.8, 0.1, 0.1],
    "merge_gap_ms": 400,
    "max_segment_s": 25,
    "max_whisper_tokens": 448,
    "ctc_stride": 640,
    "normalization": "NFC lowercase, retain palatalization, join interrupted words, drop partial endings",
}


def files_by_id():
    entries = defaultdict(dict)
    for path in sorted(FINKA.rglob("*")):
        ext = path.suffix.lower()
        if ext not in {".wav", ".txt", ".textgrid"} or path.parent == FINKA:
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in path.parts):
            continue
        if ext in entries[path.stem]:
            raise ValueError(f"Duplicate {path}")
        entries[path.stem][ext] = path
    for name, files in entries.items():
        if set(files) != {".wav", ".txt", ".textgrid"}:
            raise ValueError(f"Missing audio or transcription: {name}")
    if not entries:
        raise ValueError("Положите WAV, TXT и TextGrid в data/finka")
    return entries


def cache_audio(item):
    name, files = item
    path = files[".wav"]
    source_hash = sha(path)
    wav = ROOT / "wav" / f"{source_hash}-pcm16-v1.wav"
    info = sf.info(path)
    if (info.samplerate, info.channels, info.subtype) != (44100, 1, "PCM_16"):
        raise ValueError(f"Unexpected format: {path}")
    wav.parent.mkdir(parents=True, exist_ok=True)
    if not wav.exists():
        convert_audio(path, wav)
    out = sf.info(wav)
    if (out.samplerate, out.channels, out.subtype) != (RATE, 1, "PCM_16") or abs(
        out.duration - info.duration
    ) > 1 / RATE:
        raise ValueError(f"Invalid decoded WAV: {wav}")

    return dict(
        source="finka",
        record_id=name,
        locality=name.split("_")[0],
        dialect="border",
        audio_path=str(path),
        wav_path=str(wav),
        source_sha256=source_hash,
        pcm_sha256=sha(wav),
        frames=out.frames,
        seconds=info.duration,
        txt_path=str(files[".txt"]),
        grid_path=str(files[".textgrid"]),
        txt_sha256=sha(files[".txt"]),
        grid_sha256=sha(files[".textgrid"]),
    )


def cache_finka():
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(cache_audio, files_by_id().items()))


ROLE_FILE = Path(__file__).with_name("roles.csv")
MARKER = re.compile(
    r"@|\(\s*[-–]+\s*[-–]*\s*\)|\[\?\]|\(\s*\)|\((?:laulaa|laulavat|lausuu runon|itkee|nauraa|yskii|tauko)\)|\[(?:lukee|laulaa|matkii|katko|kommentoi|venäjäksi)[^\]]*\]",
    re.IGNORECASE,
)
GLOSS = re.compile(r"\[(?:ven\.|karj\.|=|suom\.)[^\]]*\]", re.IGNORECASE)


def normalize(text, source):
    text = unannotate(text).lower()
    if source == "finka":
        text = GLOSS.sub(" ", text).replace("´", "'").replace("*", "")
        text = re.sub(r"(?<=\w)\((?=\w)", "", text)
        text = re.sub(r"(?<=\w)-(?=\w)", "", text)
        text = re.sub(r"\b[\w']+-(?=\s|$|[,?.!])", " ", text)
    chars = []
    for i, ch in enumerate(text):
        if (
            ch.isalnum()
            or unicodedata.category(ch).startswith("M")
            or (
                ch == "'"
                and i
                and text[i - 1].isalpha()
                and (source == "finka" or i + 1 < len(text) and text[i + 1].isalpha())
            )
        ):
            chars.append(ch)
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


def role_map():
    with ROLE_FILE.open(encoding="utf8") as f:
        roles = list(csv.DictReader(f))
    return {(r["locality"], r["informant"]): r for r in roles}


def identity(record, registry):
    stem, tape = record["record_id"].split("_SKNA_")
    locality, *samples = stem.split("_")
    assigned = {}
    interviewers = set()
    for sample in samples:
        if not re.fullmatch(r"\d{2}[mn][A-Z]", sample):
            raise ValueError(sample)
        if (locality, sample[:-1]) not in registry:
            raise ValueError(f"Укажите дорожки {locality} {sample[:-1]} в kt3/roles.csv")
        item = registry[locality, sample[:-1]]
        assigned[item["tier"]] = (f"finka:{locality}:{sample[:-1]}", item["evidence"])
        interviewers.update(item["interviewers"].split("|"))
    record["speaker_keys"] = sorted(v[0] for v in assigned.values())
    record["parent"] = "SKNA:" + tape.split("_")[0]
    return assigned, interviewers


def words(text):
    return re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", text.lower()))


def inspect_grid(record, registry, roles, excluded):
    from praatio import textgrid

    assigned, interviewers = identity(record, registry)
    grid = textgrid.openTextgrid(record["grid_path"], includeEmptyIntervals=True)
    path = Path(record["txt_path"])
    transcript = path.read_text(encoding="utf-8-sig")
    if not set(assigned) <= set(grid.tierNames) or "original" not in grid.tierNames:
        raise ValueError(f"Missing tier: {path}")
    if abs(grid.maxTimestamp - record["seconds"]) > 1 / RATE:
        raise ValueError(f"Duration mismatch: {path}")
    original = grid.getTier("original").entries
    raw = []
    for name in grid.tierNames:
        entries = grid.getTier(name).entries
        if abs(entries[0].start) > 1e-6 or abs(entries[-1].end - grid.maxTimestamp) > 1e-6:
            raise ValueError(f"Incomplete tier {path} {name}")
        if any(a.end <= a.start or abs(a.end - b.start) > 1e-6 for a, b in pairwise(entries)):
            raise ValueError(f"Invalid timing {path} {name}")
        if name == "original":
            continue
        key, evidence = assigned.get(name, ("", "unresolved speaker"))
        role = "informant" if key else "interviewer" if name in interviewers else "unknown"
        if role == "interviewer":
            evidence = "interview questions or introduction"
        if role == "informant" and not re.search(r"(?<!\w)" + re.escape(name) + r"\s*:", transcript):
            raise ValueError(f"Unconfirmed tier {path} {name}")
        roles.append(
            dict(
                record_id=record["record_id"],
                tier=name,
                role=role,
                speaker_key=key,
                evidence=evidence,
                reviewed="text_and_metadata",
            )
        )
        for e in entries:
            if e.label.strip():
                raw.append((e.start, e.end, e.label.strip(), name, key, role))
    raw.sort()
    record["intervals"] = len(raw)
    record["format"] = (
        "long" if "item []:" in Path(record["grid_path"]).read_text(encoding="utf-8-sig") else "short"
    )
    spoken = Counter(words(" ".join(x[2] for x in raw)))
    txt_words = Counter(words(transcript))
    orig_words = Counter(words(" ".join(e.label for e in original)))
    record["txt_word_coverage"] = sum((spoken & txt_words).values()) / sum(spoken.values())
    record["original_word_coverage"] = sum((spoken & orig_words).values()) / sum(spoken.values())
    overlap = set()
    for i, (_, end, *_) in enumerate(raw):
        for j in range(i + 1, len(raw)):
            if raw[j][0] >= end:
                break
            overlap.update((i, j))
    record["overlap_intervals"] = len(overlap)
    accepted = []
    orig_index = 0
    for i, (a, b, text, tier, key, role) in enumerate(raw):
        start, end = round(a * RATE), min(round(b * RATE), record["frames"])
        while orig_index < len(original) and original[orig_index].end <= a:
            orig_index += 1
        context = []
        for j in range(orig_index, len(original)):
            if original[j].start >= b:
                break
            context.extend(words(original[j].label))
        tokens = words(text)
        match = sum((Counter(tokens) & Counter(context)).values()) / max(1, len(tokens))
        norm = normalize(text, "finka")
        reason = None
        if role != "informant":
            reason = role
        elif i in overlap:
            reason = "overlap"
        elif MARKER.search(text):
            reason = "unclear_or_non_speech"
        elif not norm or start >= end:
            reason = "empty"
        elif match < 0.8:
            reason = "original_mismatch"
        elif len(norm.split()) < 2 and b - a > 10:
            reason = "sparse_annotation"
        if reason:
            excluded.append(
                dict(
                    record_id=record["record_id"],
                    tier=tier,
                    start_sample=start,
                    end_sample=end,
                    reason=reason,
                )
            )
        else:
            accepted.append(
                dict(
                    index=i,
                    start=start,
                    end=end,
                    raw=text,
                    text=norm,
                    speaker=key,
                    tier=tier,
                    original_coverage=round(match, 4),
                )
            )
    record["eligible_seconds"] = sum(x["end"] - x["start"] for x in accepted) / RATE
    return accepted


def inspect_vepkar():
    folder = ROOT / "vepkar"
    splits, _ = prepare_vepkar(folder, SEED)
    assignment = {
        row["id"]: "diagnostic" if split == "test" else split
        for split, rows in splits.items()
        for row in rows
    }
    records = []
    for old in load(folder / "source_audit.json"):
        ident = old["id"]
        if "wav" not in old or "txt" not in old:
            raise ValueError(f"Проверьте аудио и расшифровку VepKar для {ident}")
        audio = Path(old["audio"])
        txt = Path(old["txt"])
        pcm = Path(old["wav"])
        records.append(
            dict(
                source="vepkar",
                record_id=ident,
                locality=old["place"],
                dialect=old["dialect"],
                audio_path=str(audio),
                txt_path=str(txt),
                wav_path=str(pcm),
                source_sha256=old["audio_sha"],
                txt_sha256=old["txt_sha"],
                pcm_sha256=old["pcm_sha"],
                frames=old["frames"],
                seconds=old["duration"],
                parent="vepkar:" + old["parent"],
                speaker_keys=["vepkar:" + x for x in old["speaker_keys"]],
                split=assignment.get(ident, "excluded"),
                reasons=old["reasons"],
                reference=old["reference"],
            )
        )
    for folder in ("audio", "transcripts"):
        paths = {
            str(p) for p in (VEPKAR / folder).rglob("*") if p.is_file() and not p.name.startswith(".")
        }
        if paths != {r["audio_path" if folder == "audio" else "txt_path"] for r in records}:
            raise ValueError(f"Unindexed files in {folder}")
    return records


def inspect_sources():
    finka = cache_finka()
    roles, excluded, intervals = [], [], {}
    registry = role_map()
    for record in finka:
        intervals[record["record_id"]] = inspect_grid(record, registry, roles, excluded)
    records = finka + inspect_vepkar()
    for r in records:
        if r["source"] == "vepkar" and r["reasons"]:
            excluded.append(
                dict(
                    record_id=r["record_id"],
                    start_sample=0,
                    end_sample=r["frames"],
                    reason=r["reasons"][0],
                )
            )
    return records, intervals, roles, excluded


def assign_groups(records, intervals):

    links = {}

    def root(k):
        links.setdefault(k, k)
        while k != links[k]:
            links[k] = links[links[k]]
            k = links[k]
        return k

    for r in records:
        keys = [r["parent"], r["pcm_sha256"], r["source_sha256"], *r["speaker_keys"]]
        if r["source"] == "vepkar":
            text = normalize(r["reference"], "vepkar")
        else:
            text = " ".join(x["text"] for x in intervals[r["record_id"]])
        r["text_sha256"] = digest(text)
        if len(text.split()) >= 15:
            keys.append(r["text_sha256"])
        for key in keys:
            links[root(key)] = root(r["record_id"])
    grouped = defaultdict(list)
    for r in records:
        r["group_id"] = digest(root(r["record_id"]))[:16]
        grouped[r["group_id"]].append(r)
    candidates = []
    for group, rows in grouped.items():
        if rows[0]["source"] == "finka":
            if len({r["locality"] for r in rows}) != 1 or any(r["source"] != "finka" for r in rows):
                raise ValueError(f"Cross-source component: {group}")
            candidates.append((group, rows[0]["locality"], sum(r["eligible_seconds"] for r in rows)))
        elif len({r["split"] for r in rows}) != 1:
            raise ValueError(f"Conflicting historical assignments: {group}")
    return candidates


def partition(groups):
    rng = random.Random(SEED)
    places = sorted({g[1] for g in groups})
    lengths = {p: sum(g[2] for g in groups if g[1] == p) for p in places}
    total = sum(lengths.values())
    best = None

    def cost(duration, split, place, extra):
        return (
            4 * ((duration[split] + extra) / total - 0.1) ** 2
            + ((duration[split, place] + extra) / lengths[place] - 0.1) ** 2
        )

    for _ in range(1000):
        remaining = list(groups)
        assigned = {}
        counts = Counter()
        duration = Counter()
        for place in places:
            choices = [g for g in groups if g[1] == place and g[2] < total * 0.12]
            for split, g in zip(("dev", "test"), rng.sample(choices, 2)):
                assigned[g[0]] = split
                remaining.remove(g)
                duration[split, place] += g[2]
                duration[split] += g[2]
                counts[split] += 1
        rng.shuffle(remaining)
        for key, place, seconds in remaining:
            choices = [
                s for s in ("dev", "test") if counts[s] < 6 and duration[s] + seconds <= total * 0.14
            ]
            if not choices:
                assigned[key] = "train"
                continue
            choice = min(
                choices, key=lambda s: cost(duration, s, place, seconds) - cost(duration, s, place, 0)
            )
            if counts[choice] < 4 or cost(duration, choice, place, seconds) < cost(
                duration, choice, place, 0
            ):
                assigned[key] = choice
                counts[choice] += 1
                duration[choice, place] += seconds
                duration[choice] += seconds
            else:
                assigned[key] = "train"
        if min(counts["dev"], counts["test"]) < 4:
            continue
        score = sum(
            4 * (duration[s] / total - 0.1) ** 2
            + sum((duration[s, p] / lengths[p] - 0.1) ** 2 for p in places)
            for s in ("dev", "test")
        )
        if best is None or score < best[0]:
            best = score, assigned
    if best is None:
        raise ValueError("Cannot allocate independent groups")
    return best[1]


def segment(r, start, end, raw, text, speaker, method, quality=None, **extra):
    return dict(
        source=r["source"],
        record_id=r["record_id"],
        group_id=r["group_id"],
        speaker_id=speaker,
        locality=r["locality"],
        dialect=r["dialect"],
        split=r["split"],
        wav_path=r["wav_path"],
        start_sample=start,
        end_sample=end,
        raw_text=raw,
        normalized_text=text,
        alignment_method=method,
        quality=quality,
        source_sha256=r["source_sha256"],
        segment_id=digest([VERSION, r["source_sha256"], start, end, text])[:24],
        **extra,
    )


def from_vepkar(r, aligner, excluded):
    if r["split"] == "excluded":
        return []
    speaker = r["speaker_keys"][0] if len(r["speaker_keys"]) == 1 else r["group_id"]
    if r["split"] != "train":
        return [
            segment(
                r,
                0,
                r["frames"],
                r["reference"],
                normalize(r["reference"], "vepkar"),
                speaker,
                "whole_record",
                speaker_keys=r["speaker_keys"],
            )
        ]
    import torch
    import torchaudio

    from kt2.src.align import RULES

    key = digest(
        [RULES, r["pcm_sha256"], r["reference"], torch.__version__, torchaudio.__version__, "mps"]
    )
    path = Path("prepared/alignment") / f"{key}.json"
    cached = load(path)
    if cached is None:
        log(f"Выравнивание VepKar {r['record_id']}")
        cached = aligner().record(
            dict(id=r["record_id"], dialect=r["dialect"], wav=r["wav_path"], reference=r["reference"])
        )
        if str(cached["reason"]).startswith("ctc_error:"):
            raise RuntimeError(cached["reason"])
        save(path, cached)
    segments = cached["segments"]
    if not segments:
        excluded.append(
            dict(
                record_id=r["record_id"], start_sample=0, end_sample=r["frames"], reason=cached["reason"]
            )
        )
    raw = r["reference"]
    tokens = [
        (word, m.start(), m.end())
        for m in re.finditer(r"\S+", raw)
        for word in normalize(m.group(), "vepkar").split()
    ]
    pairs = []
    for s in segments:
        ids = [
            i
            for i, w in enumerate(cached["words"])
            if "start" in w and s["start"] <= w["start"] and w["end"] <= s["end"]
        ]
        if not ids or ids[-1] >= len(tokens):
            raise ValueError(f"Invalid historical alignment: {r['record_id']}")
        excerpt = raw[tokens[ids[0]][1] : tokens[ids[-1]][2]]
        if normalize(excerpt, "vepkar") != s["text"]:
            raise ValueError(f"Could not map KT2 text to raw transcript: {r['record_id']}")
        pairs.append(
            segment(
                r,
                s["start"],
                s["end"],
                excerpt,
                s["text"],
                speaker,
                "mms_fa_kt2",
                s["confidence"],
                speaker_keys=r["speaker_keys"],
            )
        )
    return pairs


def merge_intervals(r, rows):
    pending = []
    for row in rows:
        if pending:
            prev = pending[-1]
            if (
                row["speaker"] != prev["speaker"]
                or row["index"] != prev["index"] + 1
                or row["start"] - prev["end"] > RATE * 0.4
                or row["end"] - pending[0]["start"] > 25 * RATE
            ):
                yield pending
                pending = []
        pending.append(row)
    if pending:
        yield pending


def split_long(r, row, aligner, excluded):
    key = digest([VERSION, r["pcm_sha256"], row])
    cache = ROOT / "alignment" / f"{key}.json"
    result = load(cache)
    if result is None:
        wav = ROOT / "alignment" / f"{key}.wav"
        wav.parent.mkdir(parents=True, exist_ok=True)
        audio, rate = sf.read(r["wav_path"], start=row["start"], stop=row["end"], dtype="float32")
        sf.write(wav, audio, rate, subtype="PCM_16")
        result = aligner.record(
            dict(id=r["record_id"], dialect=r["dialect"], wav=str(wav), reference=row["text"])
        )
        if str(result["reason"]).startswith("ctc_error:"):
            raise RuntimeError(result["reason"])
        save(cache, result)
    # Возвращаем исходное написание после выравнивания.
    from kt2.src.common import normalize as align_normalize

    original_words = row["text"].split()
    aligned_words = result["words"]
    if [align_normalize(w) for w in original_words] != [w["word"] for w in aligned_words]:
        raise ValueError(f"Unexpected word mapping: {r['record_id']}")
    if not result["segments"]:
        excluded.append(
            dict(
                record_id=r["record_id"],
                start_sample=row["start"],
                end_sample=row["end"],
                tier=row["tier"],
                reason="long_" + str(result["reason"]),
            )
        )
    for s in result["segments"]:
        a, b = row["start"] + s["start"], row["start"] + s["end"]
        indexes = [
            i
            for i, w in enumerate(aligned_words)
            if "start" in w and w["start"] >= s["start"] and w["end"] <= s["end"]
        ]
        selected = " ".join(original_words[i] for i in indexes)
        if align_normalize(selected) != s["text"]:
            raise ValueError(f"Incorrect CTC span: {r['record_id']}")
        yield segment(
            r,
            a,
            b,
            row["raw"],
            selected,
            row["speaker"],
            "mms_fa_finka",
            s["confidence"],
            raw_span=[row["start"], row["end"]],
            tier=row["tier"],
        )


def make_pairs(records, intervals, excluded):
    import torch
    from transformers import WhisperTokenizerFast

    from kt2.src.align import Aligner

    torch.set_num_threads(4)
    tokenizer = WhisperTokenizerFast.from_pretrained("prepared/models/whisper", local_files_only=True)
    tokenizer.set_prefix_tokens(language="fi", task="transcribe", predict_timestamps=False)
    pairs = defaultdict(list)
    shared = None

    def aligner():
        nonlocal shared
        if shared is None:
            shared = Aligner("mps")
        return shared

    for r in records:
        rid = r["record_id"]
        if r["source"] == "vepkar":
            pairs[r["split"]].extend(from_vepkar(r, aligner, excluded))
            continue
        for block in merge_intervals(r, intervals[rid]):
            first, last = block[0], block[-1]
            if r["split"] == "train" and last["end"] - first["start"] > 25 * RATE:
                pairs["train"].extend(split_long(r, first, aligner(), excluded))
                continue
            pairs[r["split"]].append(
                segment(
                    r,
                    first["start"],
                    last["end"],
                    " ".join(x["raw"] for x in block),
                    " ".join(x["text"] for x in block),
                    first["speaker"],
                    "textgrid",
                    min(x["original_coverage"] for x in block),
                    tier=first["tier"],
                    interval_count=len(block),
                )
            )
    valid = []
    for row in pairs["train"]:
        n = row["end_sample"] - row["start_sample"]
        txt = row["normalized_text"]
        length = len(tokenizer(txt).input_ids) - 1
        ctc = len(txt) + sum(a == b for a, b in zip(txt, txt[1:]))
        # Учитываем повторы символов и запас в два кадра.
        if n > 30 * RATE or length > 448 or ctc > n // 640 - 2:
            excluded.append(
                dict(
                    record_id=row["record_id"],
                    start_sample=row["start_sample"],
                    end_sample=row["end_sample"],
                    reason="model_length_limit",
                )
            )
            continue
        row.update(whisper_tokens=length, ctc_min_frames=ctc)
        valid.append(row)
    pairs["train"] = valid
    return pairs


def audit():
    records, intervals, roles, excluded = inspect_sources()
    groups = assign_groups(records, intervals)
    assignment = partition(groups)
    for r in records:
        if r["source"] == "finka":
            r["split"] = assignment[r["group_id"]]
    log(f"Audited {len(records)} files, {len(groups)} FINKA groups, {len(roles)} classified tiers")
    for split in SPLITS:
        subset = [r for r in records if r["split"] == split]
        log(
            f"{split}: {len(subset)} files, FINKA candidate hours {sum(r.get('eligible_seconds', 0) for r in subset) / 3600:.3f}"
        )
    return records, intervals, roles, excluded


def read_jsonl(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    atomic(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def summarize(rows):
    return dict(
        hours=round(sum(p["end_sample"] - p["start_sample"] for p in rows) / RATE / 3600, 6),
        segments=len(rows),
        records=len({p["record_id"] for p in rows}),
        groups=len({p["group_id"] for p in rows}),
        words=sum(len(p["normalized_text"].split()) for p in rows),
    )


def build_stats(pairs):
    alphabet = sorted(set("".join(s["normalized_text"] for s in pairs["train"])))
    vocab = {"<blank>": 0, **{c: i + 1 for i, c in enumerate(alphabet)}}
    stats = {}
    for split in SPLITS:
        rows = pairs[split]
        by_group = defaultdict(list)
        for row in rows:
            by_group[row["group_id"]].append(row)
        sources = {k: summarize([p for p in rows if p["source"] == k]) for k in ("finka", "vepkar")}
        localities = {
            k: summarize([p for p in rows if p["locality"] == k])
            for k in sorted({p["locality"] for p in rows if p["source"] == "finka"})
        }
        missing = Counter(c for p in rows for c in p["normalized_text"] if c not in vocab)
        stats[split] = dict(
            **summarize(rows),
            by_group={key: summarize(group) for key, group in sorted(by_group.items())},
            sources=sources,
            localities=localities,
            unknown_characters=missing,
            unknown_fraction=sum(missing.values()) / sum(len(p["normalized_text"]) for p in rows),
        )
    return stats, vocab


def exclusion_stats(excluded):
    counts = Counter()
    samples = Counter()
    for item in excluded:
        reason = item["reason"]
        counts[reason] += 1
        samples[reason] += item["end_sample"] - item["start_sample"]
    return {
        reason: dict(count=count, hours=round(samples[reason] / RATE / 3600, 6))
        for reason, count in sorted(counts.items())
    }


def check_leaks(records, pairs):
    record_map = {r["record_id"]: r for r in records}
    if len(record_map) != len(records):
        raise ValueError("Duplicate record ID")
    used = defaultdict(dict)
    conflicts = defaultdict(set)
    ids = set()
    words_by_record = defaultdict(list)
    for split in SPLITS:
        for r in records:
            if r["split"] != split:
                continue
            keys = {
                k: [r[k]]
                for k in (
                    "record_id",
                    "group_id",
                    "parent",
                    "source_sha256",
                    "pcm_sha256",
                    "text_sha256",
                )
            }
            keys["speaker_keys"] = r["speaker_keys"]
            for k, values in keys.items():
                for value in values:
                    if used[k].setdefault(value, split) != split:
                        conflicts[k].add(value)
        last = {}
        for p in sorted(pairs[split], key=lambda p: (p["record_id"], p["start_sample"])):
            r = record_map[p["record_id"]]
            if p["segment_id"] in ids or any(
                p[k] != r[k] for k in ("source", "source_sha256", "group_id", "split", "wav_path")
            ):
                raise ValueError(f"Duplicate or incorrect provenance: {p['segment_id']}")
            ids.add(p["segment_id"])
            if (
                split != p["split"]
                or (split == "test" and r["source"] != "finka")
                or (split == "diagnostic" and r["source"] != "vepkar")
            ):
                raise ValueError(f"Wrong split: {p['record_id']}")
            if r["source"] == "finka" and p["speaker_id"] not in r["speaker_keys"]:
                raise ValueError("Unknown FINKA speaker")
            a, b = p["start_sample"], p["end_sample"]
            if not last.get(p["record_id"], 0) <= a < b <= r["frames"]:
                raise ValueError(f"Invalid or overlapping segments {p['record_id']}")
            last[p["record_id"]] = b
            text = p["normalized_text"]
            if not text or normalize(text, p["source"]) != text:
                raise ValueError(f"Invalid normalization: {p['segment_id']}")
            if split == "train" and (
                b - a > 30 * RATE
                or p["whisper_tokens"] > 448
                or p["ctc_min_frames"] > (b - a) // 640 - 2
            ):
                raise ValueError("Incompatible training pair")
            words_by_record[p["record_id"]].extend(text.split())
    if conflicts:
        raise ValueError(f"Split leakage: {dict(conflicts)}")
    shingles = {}
    repeated = Counter()
    for rid, seq in words_by_record.items():
        split = record_map[rid]["split"]
        for i in range(len(seq) - 15):
            key = tuple(seq[i : i + 16])
            other = shingles.setdefault(key, rid)
            if record_map[other]["split"] != split:
                repeated[other, rid] += 1
    if repeated:
        raise ValueError(f"Cross-split 16-word sequences: {repeated.most_common(8)}")
    return dict(
        checked_fields=list(used),
        intersections=0,
        duplicate_segments=0,
        cross_split_16grams=0,
        records_checked=len(record_map),
        segments_checked=len(ids),
    )


def audio_check(records):
    import numpy as np

    blocks = {}
    checked = 0
    for r in records:
        if r["split"] == "excluded":
            continue
        with sf.SoundFile(r["wav_path"]) as f:
            for x in f.blocks(blocksize=RATE, overlap=RATE // 2, dtype="int16"):
                if len(x) != RATE or np.max(np.abs(x.astype("int32"))) < 100:
                    continue
                key = hashlib.blake2b(x.tobytes(), digest_size=16).digest()
                other = blocks.setdefault(key, r)
                if other["split"] != r["split"]:
                    raise ValueError(
                        f"Identical PCM excerpt across splits: {other['record_id']} {r['record_id']}"
                    )
                checked += 1
    return {
        "non_silent_pcm_blocks": checked,
        "cross_split_pcm_blocks": 0,
        "block_seconds": 1,
        "hop_seconds": 0.5,
    }


def sample_listening(folder, pairs):
    rng = random.Random(SEED)
    sample = []
    for name in ("Salmi", "Suistamo", "Suojarvi", "vepkar"):
        rows = [s for s in pairs["train"] if s["locality"] == name or s["source"] == name]
        sample.extend(rng.sample(rows, min(5, len(rows))))
    index = []
    for i, row in enumerate(sample):
        path = folder / "listening" / f"{i + 1:02}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        audio, rate = sf.read(
            row["wav_path"], start=row["start_sample"], stop=row["end_sample"], dtype="int16"
        )
        sf.write(path, audio, rate, subtype="PCM_16")
        index.append(dict(row, sample=str(path.relative_to(folder))))
    save(folder / "listening/index.json", index)


def prepare():
    records, intervals, roles, excluded = audit()
    pairs = make_pairs(records, intervals, excluded)
    log("Checking split and training limits")
    checks = check_leaks(records, pairs)
    log("Scanning PCM blocks across splits")
    checks.update(audio_check(records))
    stats, vocab = build_stats(pairs)
    metadata = dict(
        version=VERSION,
        rules=RULES,
        role_map_sha=sha(ROLE_FILE),
        code_sha=sha(Path(__file__)),
        vepkar_code={
            name: sha(Path("kt2/src") / name) for name in ("prepare.py", "align.py", "common.py")
        },
        dependencies={
            k: version(k) for k in ("praatio", "soundfile", "transformers", "torch", "torchaudio")
        },
        inputs=[
            (r["record_id"], r["source_sha256"], r["txt_sha256"], r.get("grid_sha256"), r["split"])
            for r in records
        ],
    )
    folder = ROOT / digest(metadata)[:16]
    if (folder / "hashes.json").exists():
        validate(folder)
        save(ROOT / "latest.json", {"dataset_id": folder.name, "path": str(folder)})
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        write_jsonl(folder / f"{split}.jsonl", pairs[split])
    counts = Counter(p["record_id"] for split in SPLITS for p in pairs[split])
    for r in records:
        r["segments"] = counts[r["record_id"]]
        r.pop("reference", None)
    write_jsonl(folder / "recordings.jsonl", records)
    csv_out(folder / "roles.csv", roles)
    csv_out(folder / "exclusions.csv", excluded)
    save(
        folder / "audit.json",
        dict(
            version=VERSION,
            rules=RULES,
            metadata=metadata,
            checks=checks,
            raw_hours=sum(r["seconds"] for r in records) / 3600,
            files=len(records),
            roles=Counter(r["role"] for r in roles),
            reasons=Counter(e["reason"] for e in excluded),
            excluded_spans_by_reason=exclusion_stats(excluded),
            finka_intervals=sum(r.get("intervals", 0) for r in records),
            finka_overlaps=sum(r.get("overlap_intervals", 0) for r in records),
            reviewed="TextGrid, TXT, introductory turns and dialogue. No acoustic speaker verification.",
        ),
    )
    save(folder / "stats.json", stats)
    save(folder / "vocab.json", vocab)
    sample_listening(folder, pairs)
    save(
        folder / "hashes.json",
        {
            str(p.relative_to(folder)): sha(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != "hashes.json"
        },
    )
    validate(folder)
    save(ROOT / "latest.json", {"dataset_id": folder.name, "path": str(folder)})
    return folder


def validate(folder):
    expected = load(folder / "hashes.json")
    if not expected:
        raise ValueError("Missing dataset completion marker")
    for name, h in expected.items():
        if sha(folder / name) != h:
            raise ValueError(f"Manifest changed: {name}")
    records = read_jsonl(folder / "recordings.jsonl")
    pairs = {s: read_jsonl(folder / f"{s}.jsonl") for s in SPLITS}
    checks = check_leaks(records, pairs)
    for split in SPLITS:
        for pair in pairs[split]:
            if (
                pair["alignment_method"] != "mms_fa_finka"
                and normalize(pair["raw_text"], pair["source"]) != pair["normalized_text"]
            ):
                raise ValueError(f"Text mismatch: {pair['segment_id']}")
    stats, vocab = build_stats(pairs)
    if stats != load(folder / "stats.json") or vocab != load(folder / "vocab.json"):
        raise ValueError("Inconsistent dataset statistics")
    for r in records:
        for field, h in (
            ("audio_path", "source_sha256"),
            ("txt_path", "txt_sha256"),
            ("grid_path", "grid_sha256"),
            ("wav_path", "pcm_sha256"),
        ):
            if field in r and sha(Path(r[field])) != r[h]:
                raise ValueError(f"Changed input: {r[field]}")
    log(f"Validated {folder}: {checks}")
    for split, s in stats.items():
        log(
            f"{split}: {s['hours']:.4f} h, {s['segments']} segments, {s['groups']} groups, {s['records']} records"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--validate", action="store_true")
    parser.add_argument("--dataset-id")
    args = parser.parse_args()
    if args.audit:
        records, intervals, roles, excluded = audit()
        log(f"Exclusions: {Counter(x['reason'] for x in excluded)}")
    elif args.prepare:
        log(f"Dataset: {prepare()}")
    else:
        validate(ROOT / (args.dataset_id or load(ROOT / "latest.json")["dataset_id"]))
