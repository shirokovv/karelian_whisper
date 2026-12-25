import math
import os
import random
import shutil
import time

import numpy as np
import psutil
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import get_linear_schedule_with_warmup

from kt2.src.common import digest, load, log, save, sha
from kt2.src.models import sync
from kt2.src.train import rng_state

from . import h1, h2, h3
from .data import batches, seconds


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)


def memory():
    mib = 2**20
    return dict(
        rss=round(psutil.Process().memory_info().rss / mib, 1),
        allocated=round(torch.mps.current_allocated_memory() / mib, 1),
        driver=round(torch.mps.driver_allocated_memory() / mib, 1),
        swap=round(psutil.swap_memory().used / mib, 1),
    )


def create(name, cfg, vocab):
    seed_all(cfg["seed"])
    if name in ("E3", "E4"):
        return h2.CTC(name, vocab, cfg), None
    if name == "E2":
        return h3.full_whisper()
    return h1.load_model(name)


def weights(model, name):
    if name == "E1":
        return get_peft_model_state_dict(model)
    if name == "E2":
        # Выходной слой делит веса с эмбеддингами.
        return dict(model.named_parameters())
    return {
        k: v
        for k, v in model.state_dict().items()
        if k.startswith(("head.", "ssl.encoder.layers.14.", "ssl.encoder.layers.15."))
    }


def restore(model, name, path):
    tensors = load_file(path)
    if tensors.keys() != weights(model, name).keys():
        raise ValueError(f"Incomplete weights: {path}")
    if name == "E1":
        result = set_peft_model_state_dict(model, tensors)
        if result.unexpected_keys:
            raise ValueError(result.unexpected_keys)
    else:
        model.load_state_dict(tensors, strict=False)


def valid(path, identity):
    marker = load(path / "complete.json")
    if not marker:
        return False
    if marker["identity"] != identity:
        raise ValueError(f"Checkpoint protocol changed: {path}")
    if set(marker["hashes"]) != {"weights.safetensors", "state.pt", "history.json"}:
        return False
    return all((path / k).is_file() and sha(path / k) == v for k, v in marker["hashes"].items())


def latest(root, identity):
    for path in sorted(root.glob("step-*"), reverse=True):
        if valid(path, identity):
            return path
        log(f"Skipping damaged checkpoint {path}")
        path.rename(root / f".damaged-{path.name}-{time.time_ns()}")
    return None


def checkpoint(root, identity, model, name, optimizer, scheduler, history):
    step = len(history)
    dest = root / f"step-{step:07d}"
    if dest.exists() and valid(dest, identity):
        return dest
    if dest.exists():
        dest.rename(root / f".damaged-{step}-{time.time_ns()}")
    tmp = root / f".writing-{os.getpid()}-{time.time_ns()}"
    tmp.mkdir(parents=True)
    t = time.monotonic()
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in weights(model, name).items()},
        tmp / "weights.safetensors",
    )
    torch.save(
        dict(
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            rng=rng_state(),
            step=step,
            epoch=history[-1]["epoch"],
            position=history[-1]["position"],
        ),
        tmp / "state.pt",
    )
    save(tmp / "history.json", history)
    hashes = {p.name: sha(p) for p in tmp.iterdir()}
    save(tmp / "complete.json", dict(identity=identity, hashes=hashes))
    if not valid(tmp, identity):
        raise ValueError("Checkpoint verification failed")
    tmp.rename(dest)
    for old in sorted(root.glob("step-*"))[:-3]:
        shutil.rmtree(old)
    log(f"{name} saved {dest} in {time.monotonic() - t:.2f}s")
    return dest


def resume(path, model, name, optimizer, scheduler):
    restore(model, name, path / "weights.safetensors")
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["cpu"])
    torch.mps.set_rng_state(rng["mps"])
    history = load(path / "history.json")
    if len(history) != state["step"] or scheduler.last_epoch != state["step"]:
        raise ValueError("Inconsistent resume position")
    log(f"{name} restored step {len(history)}, next {len(history) + 1}")
    return history


def optimizer_for(model, name):
    if name in ("E3", "E4"):
        return torch.optim.AdamW(
            [
                dict(params=model.head.parameters(), lr=1e-4),
                dict(params=model.upper().parameters(), lr=2e-5),
            ],
            weight_decay=0.01,
        )
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4 if name == "E1" else 1e-5,
        weight_decay=0.01,
    )


def probes(model, name, unfrozen):
    if name in ("E3", "E4"):
        result = {"head": model.head.weight}
        if unfrozen:
            result["upper"] = next(model.upper()[-1].parameters())
        return result
    params = dict(model.named_parameters())
    return {
        part: next(
            p
            for k, p in params.items()
            if part in k and p.requires_grad and (name == "E2" or "lora_B" in k)
        )
        for part in ("encoder", "decoder")
    }


def update(model, processor, name, group, micro, optimizer, scheduler, unfrozen, verify):
    ctc = name in ("E3", "E4")
    if ctc:
        model.upper().requires_grad_(unfrozen)
        model.ssl.eval()
    else:
        model.train()
    optimizer.zero_grad(set_to_none=True)
    check = probes(model, name, unfrozen) if verify else {}
    before = {k: p.detach().clone() for k, p in check.items()}
    sync()
    start = time.monotonic()
    total = 0
    for i in range(0, len(group), micro):
        part = group[i : i + micro]
        loss = model.loss(part) if ctc else h1.loss(model, processor, part)
        fraction = len(part) / len(group)
        (loss * fraction).backward()
        total += loss.item() * fraction
    trainable = [p for p in model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
    if not math.isfinite(total) or not math.isfinite(norm) or norm <= 0:
        raise FloatingPointError(f"{name} loss={total}, gradient={norm}")
    lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    sync()
    elapsed = time.monotonic() - start
    changed = {k: (p.detach() - before[k]).abs().max().item() for k, p in check.items()}
    if any(not math.isfinite(v) or v <= 0 for v in changed.values()):
        raise ValueError(f"{name} unchanged parameter: {changed}")
    return dict(
        loss=total,
        gradient=norm,
        lr=lr,
        seconds=elapsed,
        changed=changed,
        audio_seconds=sum(map(seconds, group)),
        **memory(),
    )


def train(name, model, processor, rows, cfg, run, progress, stop, validate):
    root = run / "checkpoints" / name
    root.mkdir(parents=True, exist_ok=True)
    epochs = cfg["epochs"]
    order = [batches(rows, cfg["seed"], e) for e in range(epochs)]
    per_epoch = len(order[0])
    total = per_epoch * epochs
    unfreeze = max(1, math.ceil(total * 0.1))
    identity = digest([cfg, name, [r["segment_id"] for r in rows]])
    optimizer = optimizer_for(model, name)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.floor(total * 0.05), total)
    path = latest(root, identity)
    history = resume(path, model, name, optimizer, scheduler) if path else []
    last_save = time.monotonic()
    for index in range(len(history), total + 1):
        if index == total:
            optimizer.zero_grad(set_to_none=True)
            del optimizer, scheduler
            torch.mps.empty_cache()
        if index and index % per_epoch == 0:
            validate(path, index)
        if index == total:
            break
        if stop():
            if history:
                checkpoint(root, identity, model, name, optimizer, scheduler, history)
            raise InterruptedError("Stopped at optimizer boundary")
        epoch, pos = divmod(index, per_epoch)
        group = order[epoch][pos]
        first_update = int(total >= 20)
        event = update(
            model,
            processor,
            name,
            group,
            cfg["micro_batch"],
            optimizer,
            scheduler,
            index >= unfreeze,
            index in (first_update, unfreeze),
        )
        event.update(
            step=index + 1, epoch=epoch + 1, position=pos + 1, ids=[r["segment_id"] for r in group]
        )
        history.append(event)
        save(run / "logs" / f"{name}.json", history)
        progress(name, index + 1, total, history)
        if event["driver"] > 14000:
            torch.mps.empty_cache()
        refresh = (
            index + 1 < total
            and torch.mps.driver_allocated_memory() > 0.90 * torch.mps.recommended_max_memory()
        )
        if (
            (index + 1) % per_epoch == 0
            or time.monotonic() - last_save >= cfg["checkpoint_seconds"]
            or stop()
            or refresh
            or (cfg["mode"] == "smoke" and index in (0, 1))
        ):
            path = checkpoint(root, identity, model, name, optimizer, scheduler, history)
            last_save = time.monotonic()
        if refresh and not stop():
            log(f"{name} refreshing MPS worker after step {index + 1}")
            raise SystemExit(75)
    return history
