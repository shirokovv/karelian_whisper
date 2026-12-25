import argparse
import fcntl
import os
import platform
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

from kt2.src.common import digest, load, log, save, sha

from .data import manifest, seconds, smoke_rows, subset
from .prepare_dataset import ROOT

MODELS = ("B0", "B1", "E1", "E2", "E3", "E4")
RUNS = Path("runs/kt3")
CONFIG = Path("kt3/config.json")
STOP = False


def interrupt(*_):
    global STOP
    STOP = True


def environment():
    from importlib.metadata import version

    packages = (
        "torch",
        "torchaudio",
        "transformers",
        "peft",
        "gigaam",
        "jiwer",
        "numpy",
        "soundfile",
        "mlflow-skinny",
    )
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        device="mps",
        packages={p: version(p) for p in packages},
    )


def protocol(mode, hours, dataset_id=None):
    cfg = load(CONFIG)
    if not dataset_id:
        latest = load(ROOT / "latest.json")
        if not latest:
            raise ValueError("Сначала выполните python -m kt3.prepare_dataset --prepare")
        dataset_id = latest["dataset_id"]
    cfg["dataset_id"] = dataset_id
    folder = ROOT / dataset_id
    cfg.update(mode=mode, train_hours=hours, environment=environment())
    if cfg["effective_batch"] != 4 or cfg["micro_batch"] not in (1, 2, 4):
        raise ValueError("Expected effective batch 4")
    if mode == "smoke":
        cfg.update(epochs=1)
    cfg["code"] = {
        str(p): sha(p) for path in (Path("kt3"), Path("kt2/src")) for p in sorted(path.glob("*.py"))
    }
    cfg["dataset_hash"] = sha(folder / "hashes.json")
    checksums = load(folder / "hashes.json")
    for filename in ("train.jsonl", "dev.jsonl", "vocab.json", "recordings.jsonl"):
        if checksums[filename] != sha(folder / filename):
            raise ValueError(f"Changed dataset file: {filename}")
    if mode == "full":
        from .prepare_dataset import read_jsonl

        for row in read_jsonl(folder / "recordings.jsonl"):
            if sha(Path(row["wav_path"])) != row["pcm_sha256"]:
                raise ValueError("Changed PCM: " + row["record_id"])
    models = Path("prepared/models")
    cfg["weights"] = {str(p): sha(p) for p in sorted(models.rglob("*")) if p.is_file()}
    return cfg


def rows_for(cfg, split):
    smoke = cfg["mode"] == "smoke"
    if smoke and split not in ("train", "dev"):
        raise ValueError("Smoke cannot access test or diagnostic")
    rows = manifest(ROOT / cfg["dataset_id"], split)
    if smoke:
        return smoke_rows(rows)
    if split == "train":
        return subset(rows, cfg["train_hours"], cfg["seed"])
    return rows


def state(run, **values):
    current = load(run / "run_state.json", {})
    current.update(values, updated=time.time())
    save(run / "run_state.json", current)


def worker(run, name, stage):
    import torch

    from . import evaluate, train
    from .budget import record_timing

    cfg = load(run / "config.resolved.json")
    torch.set_num_threads(4)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    folder = ROOT / cfg["dataset_id"]
    start = time.monotonic()
    deadline = load(run / "run_state.json").get("deadline")

    def stop():
        return STOP or (deadline is not None and time.time() >= deadline)

    def progress(model, step, total, history):
        seconds = statistics.median(r["seconds"] for r in history[-20:])
        state(
            run,
            model=model,
            stage="train",
            step=step,
            epoch=history[-1]["epoch"],
            total=total,
            eta_seconds=round((total - step) * seconds),
            loss=history[-1]["loss"],
            memory_mib=train.memory(),
        )
        log(
            f"{model} step={step}/{total} loss={history[-1]['loss']:.4f} seconds={history[-1]['seconds']:.2f}"
        )

    def eval_progress(model, split, count, total):
        state(run, model=model, stage=split, count=count, total=total, eta_seconds=None)
        if count == total or count % 100 == 0:
            log(f"{model} {split} {count}/{total}")

    model, processor = train.create(name, cfg, load(folder / "vocab.json"))
    sync_start = time.monotonic()
    torch.mps.synchronize()
    params = sum(p.numel() for p in model.parameters())
    trainable = (
        sum(p.numel() for p in train.weights(model, name).values()) if name.startswith("E") else 0
    )
    info = dict(model=name, total_params=params, trainable_params=trainable, loaded_s=sync_start - start)
    if name in ("E3", "E4"):
        info["initial_head"] = digest(model.head.weight.detach().cpu().tolist())
    if stage == "dev":
        save(run / "logs" / f"{name}.params.json", info)
    identity = digest([cfg, name])
    dev = rows_for(cfg, "dev")
    best = run / "best" / name

    def validate(path, step):
        weights = path / "weights.safetensors"
        value = sha(weights)
        out = run / "predictions" / name / f"dev-{step:07d}"
        metrics = evaluate.evaluate(name, model, processor, dev, out, cfg, value, stop, eval_progress)
        metrics.update(step=step, weight_hash=value)
        previous = load(best / "metrics.json")
        previous_path = best / f"{previous['weight_hash']}.safetensors" if previous else None
        if (
            previous is None
            or not previous_path.is_file()
            or sha(previous_path) != previous["weight_hash"]
            or (metrics["WER"], metrics["CER"]) < (previous["WER"], previous["CER"])
        ):
            best.mkdir(parents=True, exist_ok=True)
            target = best / f"{value}.safetensors"
            if not target.exists() or sha(target) != value:
                pending = target.with_suffix(".tmp")
                pending.unlink(missing_ok=True)
                os.link(weights, pending)
                pending.replace(target)
            save(best / "metrics.json", metrics)
        save(out / "metrics.json", metrics)
        return metrics

    if stage == "dev" and name.startswith("E"):
        rows = rows_for(cfg, "train")
        history = train.train(name, model, processor, rows, cfg, run, progress, stop, validate)
        metrics = load(best / "metrics.json")
        if len(history) != cfg["epochs"] * ((len(rows) + 3) // 4):
            raise ValueError("Missing updates")
        if cfg["mode"] == "smoke":
            path = best / f"{metrics['weight_hash']}.safetensors"
            train.restore(model, name, path)
            check = evaluate.evaluate(
                name, model, processor, dev, run / "reload" / name, cfg, sha(path), stop, eval_progress
            )
            if (check["WER"], check["CER"]) != (metrics["WER"], metrics["CER"]):
                raise ValueError(f"{name} changed after reload")
    else:
        if name.startswith("E"):
            summary = load(best / "metrics.json")
            path = best / f"{summary['weight_hash']}.safetensors"
            if sha(path) != summary["weight_hash"]:
                raise ValueError("Best weights changed")
            train.restore(model, name, path)
            identity = sha(path)
        rows = dev if stage == "dev" else rows_for(cfg, stage)
        metrics = evaluate.evaluate(
            name,
            model,
            processor,
            rows,
            run / "predictions" / name / stage,
            cfg,
            identity,
            stop,
            eval_progress,
        )
    metrics.update(info, elapsed_s=time.monotonic() - start)
    record_timing(run, name, stage, metrics)
    key = f"dev-{metrics['step']:07d}" if name.startswith("E") and stage == "dev" else stage
    outputs = sorted((run / "predictions" / name / key).glob("*.json"))
    if name.startswith("E") and stage == "dev":
        outputs.append(best / f"{metrics['weight_hash']}.safetensors")
    metrics["outputs"] = {str(p.relative_to(run)): sha(p) for p in outputs}
    save(run / "completed" / f"{name}-{stage}.json", metrics)


def launch(run, name, stage, lock_fd):
    marker = run / "completed" / f"{name}-{stage}.json"
    old = load(marker)
    if (
        old
        and old.get("outputs")
        and all(
            (run / path).is_file() and sha(run / path) == checksum
            for path, checksum in old["outputs"].items()
        )
    ):
        log(f"Already complete: {name} {stage}")
        return
    state(run, model=name, stage=stage, step=0, count=0, total=None, eta_seconds=None)
    args = [sys.executable, "-m", "kt3.run_all", "--worker", name, stage, "--run-id", run.name]
    refreshed = set()
    while True:
        with subprocess.Popen(args, pass_fds=(lock_fd,)) as child:
            state(run, worker_pid=child.pid)
            while child.poll() is None:
                if STOP:
                    child.send_signal(signal.SIGTERM)
                    child.wait()
                    break
                time.sleep(0.5)
        if STOP:
            raise InterruptedError("Stopped")
        if child.returncode == 75:
            snapshot = load(run / "run_state.json")
            current = (snapshot["stage"], snapshot["step"], snapshot["count"])
            if current in refreshed:
                raise RuntimeError("No progress after MPS restart")
            refreshed.add(current)
            continue
        if child.returncode:
            raise RuntimeError(f"{name} {stage} failed: {child.returncode}")
        break
    if not load(marker):
        raise RuntimeError(f"Missing completion marker: {marker}")


def execute(run, cfg, lock_fd, baselines_only=False):
    from . import budget

    if cfg["mode"] == "benchmark":
        for name in MODELS[2:]:
            state(run, stage="benchmark", model=name)
            subprocess.run([sys.executable, "-m", "kt3.benchmark", name, str(run)], check=True)
        for name in MODELS:
            state(run, stage="inference", model=name)
            subprocess.run(
                [sys.executable, "-m", "kt3.benchmark", name, str(run), "--inference"], check=True
            )
        save(run / "inference.json", [load(run / f"{name}.inference.json") for name in MODELS])
        budget.estimate(run)
        return
    if baselines_only:
        for name in MODELS[:2]:
            launch(run, name, "dev", lock_fd)
        return
    for name in MODELS:
        launch(run, name, "dev", lock_fd)
    if cfg["mode"] == "smoke":
        budget.smoke_summary(run)
        return
    from . import h1, report

    metrics = {name: load(run / "completed" / f"{name}-dev.json") for name in MODELS}
    selection = dict(baseline=h1.select(metrics, MODELS[:2]), adapted=h1.select(metrics, MODELS[2:]))
    save(run / "selection.json", selection)
    for stage in ("test", "diagnostic"):
        for name in MODELS:
            launch(run, name, stage, lock_fd)
    report.build(run, MODELS, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for key in ("smoke", "benchmark", "from-scratch", "resume", "status", "eval-only"):
        modes.add_argument("--" + key, action="store_true")
    modes.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--run-id")
    parser.add_argument("--train-hours", type=float)
    parser.add_argument("--baselines-only", action="store_true", help="Evaluate B0/B1 on dev and pause")
    args = parser.parse_args()
    if args.baselines_only and not (args.from_scratch or args.resume):
        parser.error("--baselines-only requires --from-scratch or --resume")
    if not args.run_id:
        if not (args.smoke or args.benchmark):
            parser.error("Specify --run-id")
        args.run_id = ("smoke" if args.smoke else "benchmark") + "-" + time.strftime("%Y%m%d-%H%M%S")
    if not args.run_id.replace("-", "").replace("_", "").isalnum():
        parser.error("Invalid run ID")
    run = RUNS / args.run_id
    if args.status:
        print((run / "run_state.json").read_text())
        return
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    if args.worker:
        worker(run, *args.worker)
        return
    run.mkdir(parents=True, exist_ok=True)
    with (run / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = run / "config.resolved.json"
        old = load(config_path)
        if args.resume or args.eval_only:
            if not old:
                parser.error("No existing run")
            cfg = protocol(old["mode"], old["train_hours"], old["dataset_id"])
            if cfg != old:
                raise ValueError("Code, configuration, environment, dataset or model weights changed")
        else:
            if config_path.exists():
                parser.error("Use --resume or a fresh run ID")
            if args.from_scratch and not args.train_hours:
                parser.error("Choose an explicit --train-hours budget after benchmarking")
            if args.train_hours and not (0 < args.train_hours <= 20.0718):
                parser.error("Invalid hours")
            cfg = protocol(
                "smoke" if args.smoke else "benchmark" if args.benchmark else "full", args.train_hours
            )
            save(config_path, cfg)
            save(run / "environment.json", cfg["environment"])
            save(run / "dataset_hashes.json", load(ROOT / cfg["dataset_id"] / "hashes.json"))
            if cfg["mode"] != "benchmark":
                rows = rows_for(cfg, "train")
                save(
                    run / "train_selection.json",
                    dict(
                        ids=[row["segment_id"] for row in rows],
                        duration_hours=sum(map(seconds, rows)) / 3600,
                        updates_per_epoch=(len(rows) + 3) // 4,
                    ),
                )
        if args.eval_only:
            from .report import reevaluate

            reevaluate(run, cfg, MODELS)
            return
        if args.baselines_only and cfg["mode"] != "full":
            parser.error("--baselines-only requires a main run configuration")
        deadline = time.time() + cfg["night_seconds"] if cfg["mode"] == "full" else None
        state(
            run,
            pid=os.getpid(),
            status="running",
            mode=cfg["mode"],
            started=time.time(),
            deadline=deadline,
            error=None,
        )
        try:
            execute(run, cfg, lock.fileno(), args.baselines_only)
        except BaseException as exc:
            timed_out = deadline is not None and time.time() >= deadline
            state(
                run,
                status="interrupted" if STOP or timed_out else "failed",
                error=str(exc),
                worker_pid=None,
            )
            raise
        status, stage = (
            ("paused", "baselines-complete") if args.baselines_only else ("completed", "complete")
        )
        state(run, status=status, stage=stage, eta_seconds=0, worker_pid=None)


if __name__ == "__main__":
    main()
