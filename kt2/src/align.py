import itertools
import random
import time
import unicodedata as ud
from collections import Counter

import soundfile as sf
import torch
import torchaudio

from .common import PREP, RATE, digest, load, log, normalize, read_audio, save

RULES = dict(
    version="mms-fa-v2",
    min_word=0.30,
    mean_word=0.68,
    min_word_fraction=0.85,
    min_record_mean=0.48,
    max_internal_gap=2.5,
    min_seconds=2.5,
    max_seconds=25,
    ms_window=20000,
    ms_context=2520,
    min_coverage=0.80,
)


def romanize(word):
    table = str.maketrans("абвгдежзийклмнопрстуфхцчшщыэюяёъь", "abvgdezziiklmnoprstufhccssyeuae  ")
    word = word.lower().translate(table)
    return "".join(c for c in ud.normalize("NFKD", word) if c in "abcdefghijklmnopqrstuvwxyz'")


class Aligner:
    def __init__(self, device):
        self.device = device
        self.bundle = torchaudio.pipelines.MMS_FA
        self.model = (
            self.bundle.get_model(
                with_star=False, dl_kwargs={"model_dir": str(PREP / "torch" / "hub" / "checkpoints")}
            )
            .eval()
            .to(device)
        )
        self.tokenizer = self.bundle.get_tokenizer()
        self.aligner = self.bundle.get_aligner()

    @torch.inference_mode()
    def emission(self, samples):
        blocks = []
        window = RULES["ms_window"] * 16
        context = RULES["ms_context"] * 16
        for a in range(0, len(samples), window):
            b = min(a + window, len(samples))
            start = max(0, a - context)
            end = min(len(samples), b + context)
            if end - start < 400:
                break
            signal = torch.from_numpy(samples[start:end])[None].to(self.device)
            logits, _ = self.model(signal)
            first = (a - start) // 320
            last = min(logits.shape[1], (b - start) // 320)
            blocks.append(logits[0, first:last].cpu())
        return torch.cat(blocks)

    def record(self, r):
        samples = read_audio(r["wav"])
        words = normalize(r["reference"]).split()
        forms = [romanize(w) for w in words]
        mapping = [{"word": w, "romanized": f} for w, f in zip(words, forms)]
        if not words or sum(bool(w) for w in forms) / len(words) < RULES["min_coverage"]:
            return {"reason": "insufficient_romanization", "words": mapping, "segments": []}
        lexical = [(i, f) for i, f in enumerate(forms) if f]
        try:
            emission = self.emission(samples)
            targets = self.tokenizer([f for _, f in lexical])
            if any(not target for target in targets):
                return {"reason": "empty_ctc_tokens", "words": mapping, "segments": []}
            spans = self.aligner(emission, targets)
        except (RuntimeError, ValueError, IndexError, KeyError) as exc:
            log(f"alignment {r['id']}: {exc}")
            return {"reason": f"ctc_error: {exc}", "words": mapping, "segments": []}
        if len(spans) != len(lexical) or any(not group for group in spans):
            return {"reason": "incomplete_ctc_path", "words": mapping, "segments": []}
        for (i, _), group in zip(lexical, spans):
            mapping[i].update(
                start=group[0].start * 320,
                end=min(len(samples), group[-1].end * 320),
                score=sum(t.score * (t.end - t.start) for t in group)
                / sum(t.end - t.start for t in group),
            )
        timed = [w for w in mapping if "score" in w]
        if any(not 0 <= w["start"] < w["end"] <= len(samples) for w in timed) or any(
            a["end"] > b["start"] for a, b in zip(timed, timed[1:])
        ):
            return {"reason": "invalid_bounds", "words": mapping, "segments": []}
        if sum(w["score"] for w in timed) / len(timed) < RULES["min_record_mean"]:
            return {"reason": "low_record_confidence", "words": mapping, "segments": []}
        windows = []
        pending = []
        for word in mapping:
            if "score" not in word:
                if pending:
                    windows.append(pending)
                    pending = []
                continue
            if pending and (
                word["start"] - pending[-1]["end"] > RATE * RULES["max_internal_gap"]
                or word["end"] - pending[0]["start"] > RATE * 24.5
            ):
                windows.append(pending)
                pending = []
            pending.append(word)
        if pending:
            windows.append(pending)
        segments = []
        for group in windows:
            scores = [w["score"] for w in group]
            length = (group[-1]["end"] - group[0]["start"]) / RATE
            if (
                length < RULES["min_seconds"]
                or length > 24.5
                or len(group) < 3
                or sum(scores) / len(scores) < RULES["mean_word"]
                or sum(s >= RULES["min_word"] for s in scores) / len(scores) < RULES["min_word_fraction"]
            ):
                continue
            first, last = group[0], group[-1]
            i, j = timed.index(first), timed.index(last)
            start = max(
                0, first["start"] - 1920, (timed[i - 1]["end"] + first["start"]) // 2 if i else 0
            )
            end = min(
                len(samples),
                last["end"] + 2240,
                (last["end"] + timed[j + 1]["start"]) // 2 if j + 1 < len(timed) else len(samples),
            )
            segments.append(
                dict(
                    id=r["id"],
                    dialect=r["dialect"],
                    wav=r["wav"],
                    start=start,
                    end=end,
                    text=" ".join(w["word"] for w in group),
                    confidence=sum(scores) / len(scores),
                )
            )
        return dict(reason=None if segments else "no_quality_segments", words=mapping, segments=segments)


def pilot(records, cfg, output, *, take=None, seconds=None, deadline=None):
    groups = {}
    for r in records:
        groups.setdefault(r["dialect"], []).append(r)
    rng = random.Random(cfg["seed"])
    for collection in groups.values():
        rng.shuffle(collection)
        if take:
            collection.sort(key=lambda r: abs(r["duration"] - 60))
    ordered = [r for batch in itertools.zip_longest(*groups.values()) for r in batch if r]
    target = cfg["pilot_seconds"] if seconds is None else seconds
    segments, outcomes, aligner = [], [], None
    found = 0
    for r in ordered:
        if (take and len(segments) >= take) or found >= target or (deadline and time.time() > deadline):
            break
        if 2.5 <= r["duration"] <= 30:
            result = dict(
                reason=None,
                segments=[
                    dict(
                        id=r["id"],
                        dialect=r["dialect"],
                        wav=r["wav"],
                        start=0,
                        end=r["frames"],
                        text=normalize(r["reference"]),
                        confidence=None,
                    )
                ],
            )
        else:
            if r["duration"] <= 30:
                continue
            key = digest(
                [
                    RULES,
                    r["pcm_sha"],
                    r["reference"],
                    torch.__version__,
                    torchaudio.__version__,
                    cfg["align_device"],
                ]
            )
            cache = PREP / "alignment" / f"{key}.json"
            result = load(cache)
            if result is None:
                if aligner is None:
                    aligner = Aligner(cfg["align_device"])
                started = time.monotonic()
                result = aligner.record(r)
                result["elapsed_seconds"] = time.monotonic() - started
                if not str(result["reason"]).startswith("ctc_error:"):
                    save(cache, result)
        candidates = result["segments"]
        segments.extend(candidates)
        seconds_here = sum((s["end"] - s["start"]) / RATE for s in candidates)
        found += seconds_here
        outcomes.append(
            dict(
                id=r["id"],
                duration=r["duration"],
                kept=seconds_here,
                segments=len(candidates),
                reason=result["reason"],
                seconds=result.get("elapsed_seconds", 0),
            )
        )
        log(
            f"train pairs {r['id']}: {len(candidates)} / {r['duration']:.1f}s, kept {seconds_here:.1f}s; total {found / 60:.1f} min"
        )
    if aligner:
        del aligner
        torch.mps.empty_cache() if torch.backends.mps.is_available() else None
    save(
        output / "alignment_summary.json",
        dict(
            rules=RULES,
            records=outcomes,
            seconds=found,
            outcomes=Counter(row["reason"] or "accepted" for row in outcomes),
        ),
    )
    return segments


def listening_sample(segments, output, seed):
    sample = random.Random(seed).sample(segments, min(20, len(segments)))
    for i, item in enumerate(sample, 1):
        audio = output / "listening" / f"{i:02d}.wav"
        audio.parent.mkdir(parents=True, exist_ok=True)
        sf.write(audio, read_audio(item["wav"], item["start"], item["end"]), RATE, subtype="PCM_16")
        item.update(sample=str(audio))
    save(output / "listening" / "index.json", sample)
