import concurrent.futures
import json
import subprocess
from pathlib import Path

CONFIG = json.loads(Path("kt2/configs/experiment.json").read_text())
PATHS = {key: Path("prepared/models") / key for key in ("whisper", "mms")}


def fetch(job):
    repo, revision, dest = job
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        temp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "3",
                "--connect-timeout",
                "20",
                "--max-time",
                "3600",
                "-C",
                "-",
                f"https://huggingface.co/{repo}/resolve/{revision}/{dest.name}?download=true",
                "-o",
                str(temp),
            ],
            check=True,
        )
        temp.replace(dest)
    print(dest, flush=True)


def main():
    jobs = []
    for key, repo, extra in [
        (
            "whisper",
            "openai/whisper-small",
            "generation_config.json tokenizer.json merges.txt added_tokens.json normalizer.json",
        ),
        ("mms", "facebook/mms-1b-all", "adapter.krl.safetensors"),
    ]:
        files = (
            "config.json model.safetensors preprocessor_config.json special_tokens_map.json tokenizer_config.json vocab.json "
            + extra
        )
        jobs.extend((repo, CONFIG[key + "_revision"], PATHS[key] / file) for file in files.split())
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, jobs))


if __name__ == "__main__":
    main()
