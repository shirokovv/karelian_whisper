import subprocess
from pathlib import Path

from kt2.src.common import load, sha
from kt2.src.download import main as download_baselines


def main():
    download_baselines()
    models = load(Path("kt3/config.json"))["models"]
    directory = Path("prepared/models")
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("E3", "E4"):
        repository, revision, checksum = models[name]
        for source, extension in (("config.json", "json"), ("pytorch_model.bin", "bin")):
            target = directory / f"{name}.{extension}"
            if not target.exists():
                tmp = target.with_suffix(".part-" + extension)
                url = f"https://huggingface.co/{repository}/resolve/{revision}/{source}?download=true"
                subprocess.run(
                    ["curl", "-fLsS", "--retry", "3", "-C", "-", url, "-o", str(tmp)], check=True
                )
                if extension == "bin" and sha(tmp) != checksum:
                    raise ValueError(f"Invalid download {name}")
                tmp.replace(target)
            if extension == "bin" and sha(target) != checksum:
                raise ValueError(f"Corrupt checkpoint: {target}")


if __name__ == "__main__":
    main()
