import csv
import hashlib
import json
import re
import unicodedata as ud
from datetime import datetime
from pathlib import Path

RATE = 16000
PREP = Path("prepared")


def log(msg):
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {msg}", flush=True)


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
    temp.replace(path)


def save(path, obj):
    atomic(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def csv_out(path, rows):
    from io import StringIO

    out = StringIO()
    keys = list(dict.fromkeys(k for row in rows for k in row))
    if keys:
        writer = csv.DictWriter(out, keys)
        writer.writeheader()
        writer.writerows(rows)
    atomic(path, out.getvalue())


def unannotate(text):
    text = re.sub(r"\[(?:[.?…\s]+|(?:nakr(?:u|au)|nagrau)[.!?]*|pro\s+[^\]]*)\]", " ", text, flags=re.I)
    return ud.normalize("NFC", text.replace("ʼ", "'").replace("’", "'").replace("‘", "'"))


def normalize(text):
    text = unannotate(text).lower()
    return " ".join(
        "".join(
            char
            if char.isalnum()
            or ud.category(char).startswith("M")
            or (
                char == "'" and 0 < i < len(text) - 1 and text[i - 1].isalpha() and text[i + 1].isalpha()
            )
            else " "
            for i, char in enumerate(text)
        ).split()
    )


def convert_audio(path, destination):
    import subprocess
    from tempfile import TemporaryDirectory

    source = Path(path).absolute()
    with source.open("rb") as handle:
        magic = handle.read(16)
    suffix = (
        ".wav"
        if magic.startswith(b"RIFF") and magic[8:12] == b"WAVE"
        else ".m4a"
        if magic[4:8] == b"ftyp"
        else source.suffix
    )
    with TemporaryDirectory(dir=destination.parent) as tmp:
        source_link = Path(tmp) / ("input" + suffix)
        source_link.symlink_to(source)
        wave = Path(tmp) / "converted.wav"
        result = subprocess.run(
            [
                "/usr/bin/afconvert",
                "-f",
                "WAVE",
                "-d",
                "LEI16@16000",
                "-c",
                "1",
                str(source_link),
                str(wave),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise ValueError(
                result.stderr.strip().splitlines()[-1] if result.stderr else "afconvert decode failed"
            )
        wave.replace(destination)


def read_audio(path, start=0, end=None):
    import soundfile as sf

    source = Path(path)
    try:
        if sf.info(source).samplerate == RATE:
            audio, _ = sf.read(source, start=start, stop=end, dtype="float32", always_2d=True)
            return audio.mean(axis=1)
    except sf.LibsndfileError:
        pass
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as folder:
        wav = Path(folder) / "input.wav"
        convert_audio(source, wav)
        return read_audio(wav, start, end)
