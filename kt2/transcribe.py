import argparse
from pathlib import Path

from kt2.src.common import read_audio
from kt2.src.models import chunks_for, decode, whisper


def main():
    parser = argparse.ArgumentParser(description="Локальное распознавание карельской речи")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--merged", action="store_true")
    args = parser.parse_args()
    if not args.baseline and not args.run_id:
        parser.error("--run-id required for E1")
    root = Path("runs") / (args.run_id or "") / "whisper_lora"
    model, proc = whisper(
        adapter=None if args.baseline or args.merged else root / "best_adapter",
        merged=root / "merged_model" if args.merged else None,
    )
    audio = read_audio(args.audio)
    for start, end in chunks_for(audio, 25):
        print(
            decode(model, proc, [audio[start:end]], "B0" if args.baseline else "E1")[0].strip(),
            flush=True,
        )


if __name__ == "__main__":
    main()
