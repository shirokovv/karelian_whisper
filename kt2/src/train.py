import math
import os
import random
import shutil
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import get_linear_schedule_with_warmup

from .common import RATE, digest, load, log, read_audio, save, sha
from .evaluate import evaluate, saved_metrics
from .models import DEVICE, LORA, WHISPER, memory, param_counts, sync, whisper

REQUIRED = ("adapter_model.safetensors", "adapter_config.json", "training.pt", "trainer_state.json")


def checkpoints(root, identity):
    good = []
    for p in sorted(root.glob("step-*")):
        marker = load(p / "complete.json")
        if not marker:
            continue
        if marker.get("identity") != identity:
            raise ValueError(f"Incompatible checkpoint {p}")
        if all((p / f).is_file() and sha(p / f) == marker["hashes"].get(f) for f in REQUIRED):
            good.append(p)
        else:
            log(f"Skipping damaged checkpoint {p}")
    return good


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        cpu=torch.get_rng_state(),
        mps=torch.mps.get_rng_state(),
    )


def save_checkpoint(root, model, optimizer, scheduler, state, identity):
    step = state["global_step"]
    dest = root / f"step-{step:07d}"
    if dest in checkpoints(root, identity):
        return dest
    if dest.exists():
        dest.rename(root / f".damaged-{step}-{time.time_ns()}")
    temp = root / f".save-{os.getpid()}-{step}"
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    model.save_pretrained(temp, safe_serialization=True)
    torch.save(
        dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rng_state()),
        temp / "training.pt",
    )
    save(temp / "trainer_state.json", state)
    save(temp / "complete.json", dict(identity=identity, hashes={f: sha(temp / f) for f in REQUIRED}))
    temp.rename(dest)
    for obsolete in checkpoints(root, identity)[:-3]:
        shutil.rmtree(obsolete)
    log(f"saved checkpoint {dest}")
    return dest


def text_tokens(processor, text):
    tokens = processor.tokenizer(text).input_ids
    expected = processor.tokenizer.prefix_tokens
    if tokens[: len(expected)] != expected:
        raise ValueError("Unexpected Whisper language/task prefix")
    return tokens[1:]


def collate(processor, segments):
    waveforms = [read_audio(s["wav"], s["start"], s["end"]) for s in segments]
    assert all(0 < len(w) <= 30 * RATE for w in waveforms)
    features = processor.feature_extractor(
        waveforms, sampling_rate=RATE, return_tensors="pt"
    ).input_features
    targets = [s["tokens"] for s in segments]
    padded = processor.tokenizer.pad({"input_ids": targets}, return_tensors="pt")
    labels = padded.input_ids.masked_fill(padded.attention_mask.ne(1), -100)
    assert features.shape[1:] == (80, 3000) and labels.shape[-1] <= 448
    return features.to(DEVICE), labels.to(DEVICE)


def export_adapter(model, processor, checkpoint, dest, cfg):
    temp = dest.with_name(f".{dest.name}-{time.time_ns()}")
    temp.mkdir(parents=True)
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy2(checkpoint / f, temp / f)
    adapter_config = load(temp / "adapter_config.json")
    adapter_config.update(base_model_name_or_path=WHISPER, revision=cfg["whisper_revision"])
    save(temp / "adapter_config.json", adapter_config)
    processor.save_pretrained(temp)
    model.generation_config.save_pretrained(temp)
    with safe_open(temp / "adapter_model.safetensors", framework="pt") as file:
        assert file.keys()
    if dest.exists():
        old = dest.with_name(".previous-best")
        if old.exists():
            shutil.rmtree(old)
        dest.rename(old)
    temp.rename(dest)
    save(
        dest / "base.json",
        dict(model=WHISPER, revision=cfg["whisper_revision"], checkpoint=checkpoint.name),
    )


def train(segments, dev, run, cfg, stop, deadline=None, smoke_pause=False):
    root = run / "whisper_lora" / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    identity = digest([segments, dev, cfg, LORA])
    existing = checkpoints(root, identity)
    checkpoint = existing[-1] if existing else None
    model, processor = whisper(checkpoint, train=True)
    model.config.use_cache = False
    segments = [dict(s, tokens=text_tokens(processor, s["text"])) for s in segments]
    segments = [s for s in segments if 4 < len(s["tokens"]) <= 448]
    save(run / "manifests" / "train_pairs_resolved.json", segments)
    if not segments:
        raise ValueError("No admissible Whisper training pairs")
    accumulation = cfg["accumulation"]
    batches = math.ceil(len(segments) / accumulation)
    max_steps = min(batches * cfg["epochs"], cfg.get("max_steps", 10**9))
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], foreach=False)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, math.ceil(max_steps * cfg["warmup_ratio"]), max_steps
    )
    state = dict(global_step=0, history=[], identity=identity)
    if checkpoint:
        state = load(checkpoint / "trainer_state.json")
        restored = torch.load(checkpoint / "training.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(restored["optimizer"])
        scheduler.load_state_dict(restored["scheduler"])
        random.setstate(restored["rng"]["python"])
        np.random.set_state(restored["rng"]["numpy"])
        torch.set_rng_state(restored["rng"]["cpu"])
        torch.mps.set_rng_state(restored["rng"]["mps"])
        assert len(optimizer.state) == len(trainable) and scheduler.last_epoch == state["global_step"]
        active = next(iter(optimizer.state.values()))
        assert int(active["step"].item()) == state["global_step"]
        from peft import get_peft_model_state_dict
        from safetensors.torch import load_file

        saved = load_file(checkpoint / "adapter_model.safetensors")
        assert all(torch.equal(v.cpu(), saved[k]) for k, v in get_peft_model_state_dict(model).items())
        save(
            run / "resume_verified.json",
            dict(
                step=state["global_step"],
                scheduler=scheduler.last_epoch,
                optimizer=int(active["step"].item()),
                weights_equal=True,
            ),
        )
        del restored
        log(f"resumed state at global_step={state['global_step']}")
    if len(segments) > 1:
        a, b = sorted(segments, key=lambda s: len(s["tokens"]))[:: len(segments) - 1]
        if len(a["tokens"]) != len(b["tokens"]):
            _, mask_test = collate(processor, [a, b])
            assert (mask_test[0, len(a["tokens"]) :] == -100).all()
    counts = param_counts(model, True)
    log(f"training pairs={len(segments)} updates={max_steps} {counts}")
    meter = load(run / "validation.json", [])
    best = min(meter, key=lambda e: (e["WER"], e["global_step"])) if meter else None
    best_path = run / "whisper_lora" / "best_adapter"

    def validate(cp):
        nonlocal best
        if any(e["global_step"] == state["global_step"] for e in meter):
            return
        sync()
        model.config.use_cache = True
        val_dir = run / "validation" / cp.name
        metrics = saved_metrics(val_dir, "E1", "dev") or evaluate(
            model, processor, dev, val_dir, "E1", "dev", cfg, cp, stop=stop
        )
        metrics.update(global_step=state["global_step"])
        if best is None or metrics["WER"] < best["WER"]:
            export_adapter(model, processor, cp, best_path, cfg)
            best = metrics
        meter.append(metrics)
        save(run / "validation.json", meter)
        model.config.use_cache = False
        model.train()

    step = state["global_step"]
    if step and (step % batches == 0 or step == max_steps) and not stop():
        validate(checkpoint)
    for i in range(step, max_steps):
        if stop():
            break
        if deadline and time.time() >= deadline and state["global_step"]:
            break
        epoch, within = divmod(i, batches)
        order = list(range(len(segments)))
        random.Random(seed + epoch).shuffle(order)
        group = [segments[j] for j in order[within * accumulation : (within + 1) * accumulation]]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses, timings = [], []
        for sample in group:
            t0 = time.monotonic()
            inputs, labels = collate(processor, [sample])
            loss = model(input_features=inputs, labels=labels, use_cache=False).loss
            (loss / len(group)).backward()
            sync()
            losses.append(loss.detach().item())
            timings.append(time.monotonic() - t0)
        if not all(math.isfinite(x) for x in losses):
            raise FloatingPointError(losses)
        update = time.monotonic()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if not math.isfinite(norm.item()) or norm.item() == 0:
            raise FloatingPointError(f"Invalid LoRA gradient norm {norm.item()}")
        optimizer.step()
        scheduler.step()
        sync()
        update_seconds = time.monotonic() - update
        step = state["global_step"] = i + 1
        event = dict(
            step=step,
            loss=sum(losses) / len(losses),
            micro_seconds=timings,
            update_seconds=update_seconds,
            grad_norm=norm.item(),
            lr=scheduler.get_last_lr()[0],
            **memory(),
        )
        state["history"].append(event)
        save(run / "training_history.json", state["history"])
        eta = (max_steps - step) * (sum(timings) + update_seconds) / 60
        log(
            f"train {step}/{max_steps} epoch={epoch + 1} loss={event['loss']:.4f} grad={norm.item():.3f} ETA={eta:.1f}min {memory()}"
        )
        validate_now = step % batches == 0 or step == max_steps
        if step % cfg["checkpoint_steps"] == 0 or validate_now or stop() or smoke_pause:
            checkpoint = save_checkpoint(root, model, optimizer, scheduler, state, identity)
        if smoke_pause and step == 2:
            assert any(
                torch.count_nonzero(p).item()
                for n, p in model.named_parameters()
                if "lora_B" in n and p.requires_grad
            )
            save(run / "smoke_ready.json", {"pid": os.getpid(), "step": step})
            while not stop():
                time.sleep(0.1)
        if stop():
            return None
        if validate_now:
            validate(checkpoint)
            if step - best["global_step"] >= 2 * batches:
                break
    if stop():
        return None
    if not state["global_step"]:
        raise RuntimeError("Training produced no optimizer updates")
    checkpoint = save_checkpoint(root, model, optimizer, scheduler, state, identity)
    if not meter or deadline and time.time() >= deadline:
        validate(checkpoint)
    save(
        run / "training_complete.json",
        dict(
            global_step=state["global_step"],
            best=best,
            **counts,
            seconds=sum(sum(e["micro_seconds"]) + e["update_seconds"] for e in state["history"]),
        ),
    )
    return best_path
