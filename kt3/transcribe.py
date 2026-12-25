import argparse
from pathlib import Path

from kt2.src.common import load, read_audio, sha
from kt2.src.models import chunks_for, decode, whisper

from .prepare_dataset import ROOT
from .train import create, restore


def load_run(run_id, name):
    run = Path("runs/kt3") / run_id
    cfg = load(run / "config.resolved.json")
    if not cfg:
        raise FileNotFoundError(run / "config.resolved.json")
    vocab = load(ROOT / cfg["dataset_id"] / "vocab.json")
    model, processor = create(name, cfg, vocab)
    if name.startswith("E"):
        best = run / "best" / name
        checksum = load(best / "metrics.json")["weight_hash"]
        path = best / f"{checksum}.safetensors"
        if sha(path) != checksum:
            raise ValueError(f"Повреждены веса {path}")
        restore(model, name, path)
    return model.eval(), processor


def main():
    parser = argparse.ArgumentParser(description="Распознать аудиофайл")
    parser.add_argument("audio", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-id")
    source.add_argument("--model-dir", type=Path)
    parser.add_argument("--model", choices=("B0", "B1", "E1", "E2", "E3", "E4"), default="E2")
    args = parser.parse_args()
    if args.model_dir:
        if args.model != "E2":
            parser.error("Для --model-dir нужен экспорт Whisper E2")
        model, processor = whisper(merged=args.model_dir)
    else:
        model, processor = load_run(args.run_id, args.model)
    audio = read_audio(args.audio)
    if not len(audio):
        parser.error("Пустой аудиофайл")
    for start, end in chunks_for(audio, 25):
        chunk = [audio[start:end]]
        if args.model in ("E3", "E4"):
            import torch

            with torch.inference_mode():
                text = model.decode(chunk)
        else:
            text = decode(model, processor, chunk, args.model)
        print(text[0].strip(), flush=True)


if __name__ == "__main__":
    main()
