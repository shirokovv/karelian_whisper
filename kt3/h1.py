from kt2.src.models import mms, whisper
from kt2.src.train import text_tokens

from .data import waveform


def load_model(name):
    if name == "B1":
        return mms()
    return whisper(train=name == "E1")


def loss(model, processor, rows):
    audio = [waveform(r) for r in rows]
    features = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
    targets = [text_tokens(processor, r["normalized_text"]) for r in rows]
    padded = processor.tokenizer.pad({"input_ids": targets}, pad_to_multiple_of=32, return_tensors="pt")
    labels = padded.input_ids.masked_fill(padded.attention_mask.ne(1), -100)
    return model(
        input_features=features.input_features.to("mps"), labels=labels.to("mps"), use_cache=False
    ).loss


def select(metrics, candidates):
    return min(candidates, key=lambda name: (metrics[name]["WER"], metrics[name]["CER"], name))


def improvement(baseline, candidate):
    return 100 * (baseline - candidate) / baseline if baseline else None


def hypothesis(wer, baseline, adapted):
    main = improvement(wer[baseline], wer["E1"])
    return dict(
        baseline=baseline,
        candidate="E1",
        relative_percent=main,
        supported=main >= 10 if main is not None else None,
        best_adapted=adapted,
        best_relative_percent=improvement(wer[baseline], wer[adapted]),
    )
