import argparse
from pathlib import Path

from .transcribe import load_run


def main():
    parser = argparse.ArgumentParser(description="Сохранить Whisper для Transformers")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Укажите новую папку")
    model, processor = load_run(args.run_id, "E2")
    model.cpu().save_pretrained(args.output, safe_serialization=True)
    processor.save_pretrained(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
