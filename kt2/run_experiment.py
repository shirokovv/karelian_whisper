import argparse
import fcntl
import importlib.metadata
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path("prepared/matplotlib").absolute()))

from kt2.src.common import PREP, load, log, save, sha

BASE = Path("runs")
CONFIG = Path("kt2/configs/experiment.json")
STOP = False


def sigstop(signum, frame):
    global STOP
    STOP = True
    log(f"Signal {signal.Signals(signum).name}; stopping safely")


def stopped():
    return STOP


def now_id(prefix):
    return time.strftime(prefix + "-%Y%m%d-%H%M%S") + f"-{os.getpid()}"


def run_lock(file):
    file.parent.mkdir(parents=True, exist_ok=True)
    lock = file.open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Уже есть активный процесс этого эксперимента")
    return lock


def device_config(cfg):
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    torch.set_num_threads(5)
    cfg.setdefault("align_device", "mps")
    cfg.setdefault("mms_device", "mps")


def state(run, stage, **extra):
    old = load(run / "run_state.json", {})
    old.update(extra, stage=stage, pid=os.getpid(), updated_at=time.time())
    save(run / "run_state.json", old)
    log(f"{run.name}: {stage} python PID={os.getpid()}")


def prepare_run(run, cfg):
    from kt2.src.prepare import prepare

    checkpoints = run / "manifests"
    records, audit = prepare(checkpoints, cfg["seed"])
    cfg.update(
        window_rule="equal_nonoverlap_25s",
        normalization="NFC, lower, annotated non-speech removal, punctuation to spaces, internal apostrophe, CER no spaces",
        manifest_sha=audit["hashes"],
        metadata_sha=audit["metadata_sha"],
    )
    files = [
        Path("kt2/run_experiment.py"),
        Path("kt2/transcribe.py"),
        *sorted(Path("kt2/src").glob("*.py")),
    ]
    cfg["code"] = {str(p): sha(p) for p in files if p.is_file()}
    resolved = run / "resolved_config.json"
    previous = load(resolved)
    if previous and previous != cfg:
        raise ValueError("Конфигурация, исходные данные или код изменились. Создайте новый run.")
    save(resolved, cfg)
    import torch

    save(
        run / "environment.json",
        dict(
            python=sys.version,
            os=platform.platform(),
            arch=platform.machine(),
            mps=torch.backends.mps.is_available(),
            command=sys.argv,
            packages={d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        ),
    )
    return records, audit


def infer(name, records, folder, split, cfg, adapter=None):
    from kt2.src.evaluate import evaluate
    from kt2.src.models import clean, mms, whisper

    device = cfg["mms_device"] if name == "B1" else "mps"
    model, proc = mms(device) if name == "B1" else whisper(adapter)
    try:
        return evaluate(model, proc, records, folder, name, split, cfg, adapter, device, stopped)
    finally:
        del model, proc
        clean()


def export_and_verify(run, cfg, records, merge):
    base = run / "whisper_lora"
    adapter = base / "best_adapter"
    marker = base / ("merged_verified.json" if merge else "adapter_verified.json")
    record = next((r for r in records if r["duration"] <= 25), records[0])
    command = [
        sys.executable,
        "-u",
        "-m",
        "kt2.run_experiment",
        "--verify-worker",
        "--run-id",
        run.name,
        "--verify-wav",
        record["wav"],
    ]
    if merge:
        command.append("--merge")
    if not marker.is_file():
        subprocess.run(command, check=True)
    if not marker.is_file() or not adapter.is_dir():
        raise RuntimeError("Export validation missing")


def verify_worker(run, args):
    import shutil

    import torch

    from kt2.src.common import read_audio
    from kt2.src.models import clean, decode, whisper

    base = run / "whisper_lora"
    adapter = base / "best_adapter"
    audio = read_audio(args.verify_wav, end=18 * 16000)
    model, proc = whisper(adapter)
    prediction = decode(model, proc, [audio], "E1")[0]
    save(
        base / "adapter_verified.json",
        dict(
            text=prediction,
            wav=args.verify_wav,
            pid=os.getpid(),
            weights_sha=sha(adapter / "adapter_model.safetensors"),
        ),
    )
    if args.merge:
        dest = base / "merged_model"
        temp = base / f".merged-{os.getpid()}"
        with torch.no_grad():
            model = model.to("cpu").merge_and_unload()
            model.save_pretrained(temp, safe_serialization=True)
            proc.save_pretrained(temp)
        del model, proc
        clean()
        model, proc = whisper(merged=temp)
        merged = decode(model, proc, [audio], "E1")[0]
        if dest.exists():
            shutil.rmtree(dest)
        temp.rename(dest)
        save(
            base / "merged_verified.json",
            dict(
                adapter_prediction=prediction,
                merged_prediction=merged,
                exact_text_match=prediction == merged,
                pid=os.getpid(),
            ),
        )
        log(f"merged decoded; exact text match={prediction == merged}")


def smoke(run, cfg):
    from kt2.src.align import listening_sample, pilot
    from kt2.src.models import clean

    records, audit = prepare_run(run, cfg)
    dev = sorted(records["dev"], key=lambda r: abs(r["duration"] - 45))[:2]
    save(run / "smoke_dev.json", dev)
    state(run, "smoke_baselines")
    b0 = infer("B0", dev, run / "smoke_predictions", "dev", cfg)
    state(run, "smoke_alignment")
    segments = pilot(records["train"], cfg, run / "manifests", take=14)
    segments = segments[:16]
    if len(segments) < 10:
        raise RuntimeError("Smoke requires at least ten real training segments")
    save(run / "smoke_pairs.json", segments)
    listening_sample(segments, run / "manifests", cfg["seed"])
    clean()
    state(run, "smoke_signal_and_resume")
    cmd = [sys.executable, "-u", "-m", "kt2.run_experiment", "--smoke-worker", "--run-id", run.name]
    first = subprocess.Popen([*cmd, "--pause"])
    try:
        while not (run / "smoke_ready.json").exists():
            if first.poll() is not None or STOP:
                raise RuntimeError("Smoke first subprocess exited before checkpoint")
            time.sleep(0.2)
        first.send_signal(signal.SIGTERM)
        if first.wait(timeout=60) != 0:
            raise RuntimeError("Smoke first subprocess failed after SIGTERM")
    finally:
        if first.poll() is None:
            first.terminate()
    subprocess.run(cmd, check=True)
    proof = load(run / "resume_verified.json")
    history = load(run / "training_history.json")
    assert proof["step"] == 2 and history[-1]["step"] == 4
    export_and_verify(run, cfg, dev, False)
    export_and_verify(run, cfg, dev, True)
    finish_smoke(run, cfg, dev, b0)


def finish_smoke(run, cfg, dev, b0):
    history = load(run / "training_history.json")
    proof = load(run / "resume_verified.json")
    assert proof["step"] == 2 and history[-1]["step"] == 4
    state(run, "smoke_B1")
    weight_file = PREP / "models" / "mms" / "model.safetensors"
    limit = time.monotonic() + 600
    while (
        not weight_file.is_file()
        and weight_file.with_suffix(".safetensors.part").exists()
        and time.monotonic() < limit
        and not stopped()
    ):
        time.sleep(2)
    b1 = infer("B1", dev, run / "smoke_predictions", "dev", cfg)
    val = load(run / "training_complete.json")["best"]
    measurement = dict(
        run_id=run.name,
        micro_seconds=statistics.median(x for r in history for x in r["micro_seconds"]),
        optimizer_overhead_seconds=statistics.median(r["update_seconds"] for r in history),
        optimizer_step_seconds=statistics.median(
            sum(r["micro_seconds"]) + r["update_seconds"] for r in history
        ),
        microbatches=sum(len(r["micro_seconds"]) for r in history),
        resource=history[-1],
        dev_inference_ratio={
            r["model"]: r["inference_time"] / (r["duration_hours"] * 3600) for r in (b0, b1, val)
        },
        baseline_dev=[b0, b1],
        lora_dev=val,
        checkpoint_resume=proof,
    )
    save(run / "smoke_result.json", measurement)
    save(PREP / "smoke_latest.json", measurement)
    state(run, "complete")
    log(f"Smoke results {measurement}")


def pipeline(run, cfg):
    from kt2.src.align import listening_sample, pilot
    from kt2.src.models import clean
    from kt2.src.report import report
    from kt2.src.train import train

    started = time.time()
    prior = load(run / "run_state.json", {})
    if prior.get("stage") == "complete":
        log(f"Already complete: {run}/results/report.md")
        return
    state(run, "prepare")
    records, audit = prepare_run(run, cfg)
    metrics = []
    results = run / "results"
    prediction = run / "predictions"
    choice = run / "baseline_selection.json"
    best_name = load(choice, {}).get("model")
    selected = results / "pipeline_error.json"
    try:
        for name in ("B0", "B1"):
            state(run, f"baseline_{name}_dev")
            path = prediction / name / "dev" / "metrics.json"
            item = load(path)
            try:
                metrics.append(
                    item
                    if item and item.get("coverage") == 1
                    else infer(name, records["dev"], prediction, "dev", cfg)
                )
            except (OSError, RuntimeError, ValueError) as exc:
                if name != "B1" or stopped():
                    raise
                log(f"B1 dev unavailable, continuing with partial comparison: {exc}")
                save(results / "B1_dev_error.json", {"error": str(exc)})
        best_name = min(metrics, key=lambda r: (r["WER"], r["CER"], r["model"]))["model"]
        if load(choice, {"model": best_name})["model"] != best_name:
            raise ValueError("Dev baseline selection changed")
        save(choice, dict(model=best_name, tiebreak=["WER", "CER", "B0 before B1"], metrics=metrics))
        report(run, results, prediction, records, audit, cfg, best_name, metrics)
        state(run, "align_train")
        pairs_path = run / "manifests" / "train_pairs.json"
        pairs = load(pairs_path)
        if pairs is None:
            pairs = pilot(
                records["train"],
                cfg,
                run / "manifests",
                deadline=started + cfg["night_budget_seconds"] * 0.27,
            )
            if sum(s["end"] - s["start"] for s in pairs) < 16000 * 300:
                raise RuntimeError(
                    "Менее пяти минут пригодных пар. Baseline сохранены; для обучения требуется надёжное выравнивание."
                )
            listening_sample(pairs, run / "manifests", cfg["seed"])
            save(pairs_path, pairs)
        clean()
        state(run, "train")
        proof = load(run / "training_complete.json")
        adapter = run / "whisper_lora" / "best_adapter"
        if proof is None:
            reserve = cfg.get("evaluation_reserve_seconds", 3600)
            deadline = min(
                time.time() + cfg["train_budget_seconds"],
                started + cfg["night_budget_seconds"] - reserve,
            )
            adapter = train(pairs, records["dev"], run, cfg, stopped, deadline)
            if adapter is None or stopped():
                raise InterruptedError("Training interrupted after saving")
            proof = load(run / "training_complete.json")
        metrics.append(proof["best"])
        state(run, "verify_adapter")
        export_and_verify(run, cfg, records["dev"], False)
        for name in ("B0", "B1", "E1"):
            state(run, f"evaluate_{name}_test")
            path = prediction / name / "test" / "metrics.json"
            item = load(path)
            try:
                metrics.append(
                    item
                    if item and item.get("coverage") == 1
                    else infer(
                        name, records["test"], prediction, "test", cfg, adapter if name == "E1" else None
                    )
                )
            except (OSError, RuntimeError, ValueError) as exc:
                if name != "B1" or stopped():
                    raise
                log(f"B1 test unavailable, saving partial comparison: {exc}")
                save(results / "B1_test_error.json", {"error": str(exc)})
        report(run, results, prediction, records, audit, cfg, best_name, metrics)
        state(run, "export_merged")
        try:
            if time.time() < started + cfg["night_budget_seconds"] - 180:
                export_and_verify(run, cfg, records["dev"], True)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            log(f"Merged export incomplete: {exc}")
            save(results / "merged_export_error.json", {"error": str(exc)})
        if selected.exists():
            selected.unlink()
        state(run, "complete")
    except BaseException as exc:
        save(
            selected,
            {"type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()},
        )
        state(run, "interrupted" if isinstance(exc, InterruptedError) else "failed")
        report(run, results, prediction, records, audit, cfg, best_name, metrics, str(exc))
        if not isinstance(exc, InterruptedError):
            raise


def main():
    parser = argparse.ArgumentParser(description="Karelian ASR H1")
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in (
        "from-scratch",
        "resume",
        "smoke-test",
        "eval-only",
        "export-only",
        "smoke-worker",
        "verify-worker",
    ):
        modes.add_argument("--" + name, action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--pause", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--merge", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--verify-wav", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run_id and (Path(args.run_id).name != args.run_id or args.run_id in (".", "..")):
        parser.error("Invalid run ID")
    signal.signal(signal.SIGINT, sigstop)
    signal.signal(signal.SIGTERM, sigstop)
    if (
        args.eval_only or args.export_only or args.smoke_worker or args.verify_worker
    ) and not args.run_id:
        parser.error("--run-id required")
    if args.resume and not args.run_id:
        options = sorted(BASE.glob("night-*"))
        incomplete = [p for p in options if load(p / "run_state.json", {}).get("stage") != "complete"]
        args.run_id = (incomplete or options)[-1].name if options else None
    run = BASE / (args.run_id or now_id("smoke" if args.smoke_test else "night"))
    cfg = load(run / "resolved_config.json") or load(CONFIG)
    device_config(cfg)
    if args.verify_worker:
        verify_worker(run, args)
        return
    if args.smoke_worker:
        from kt2.src.train import train

        train(
            load(run / "smoke_pairs.json"),
            load(run / "smoke_dev.json"),
            run,
            cfg,
            stopped,
            smoke_pause=args.pause,
        )
        return
    if args.resume and args.run_id and not run.exists():
        parser.error("Requested run does not exist")
    if args.from_scratch and load(run / "resolved_config.json"):
        parser.error("Run already exists")
    _lock = run_lock(run / ".lock")
    if args.smoke_test:
        cfg.update(max_steps=4, checkpoint_steps=1, epochs=2)
        smoke(run, cfg)
    elif args.export_only:
        export_and_verify(run, cfg, load(run / "manifests" / "dev.json"), True)
    elif args.eval_only:
        from kt2.src.report import report

        records = {s: load(run / "manifests" / f"{s}.json") for s in ("train", "dev", "test")}
        if any(sha(run / "manifests" / f"{s}.json") != cfg["manifest_sha"][s] for s in records):
            raise ValueError("Fixed manifests changed")
        output = run / "evaluations" / now_id("eval")
        results = [
            infer(
                n,
                records["test"],
                output / "predictions",
                "test",
                cfg,
                run / "whisper_lora" / "best_adapter" if n == "E1" else None,
            )
            for n in ("B0", "B1", "E1")
        ]
        report(
            run,
            output,
            output / "predictions",
            records,
            load(run / "manifests" / "audit.json"),
            cfg,
            load(run / "baseline_selection.json")["model"],
            results,
        )
        log(output)
    else:
        _global_lock = run_lock(BASE / ".night.lock")
        if not (run / "resolved_config.json").exists():
            measurements = load(PREP / "smoke_latest.json")
            if measurements:
                cfg["smoke_measurements"] = measurements["run_id"]
                step = measurements["optimizer_step_seconds"]
                cfg["max_steps"] = max(1, math.floor(cfg["train_budget_seconds"] / (step * 1.45)))
                audit = load(PREP / "manifests" / "audit.json", {})
                if audit:
                    total_rtf = sum(measurements["dev_inference_ratio"].values())
                    projected = audit["split"]["test"]["hours"] * 3600 * total_rtf * 1.5
                    dev = (
                        audit["split"]["dev"]["hours"]
                        * 3600
                        * measurements["dev_inference_ratio"]["E1"]
                        * 1.5
                    )
                    cfg["evaluation_reserve_seconds"] = max(3600, math.ceil(projected + dev + 600))
        pipeline(run, cfg)


if __name__ == "__main__":
    main()
