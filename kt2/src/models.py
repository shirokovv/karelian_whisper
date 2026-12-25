import gc
import resource

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from .common import RATE
from .download import PATHS

WHISPER = "openai/whisper-small"
MMS = "facebook/mms-1b-all"
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none")
DEVICE = "mps"


def sync(device=DEVICE):
    if device == "mps":
        torch.mps.synchronize()


def memory(device=DEVICE):
    return dict(
        rss_peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
        mps_sampled_mib=round(torch.mps.current_allocated_memory() / 2**20, 1)
        if device == "mps"
        else None,
    )


def clean():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def whisper(adapter=None, train=False, device=DEVICE, merged=None):
    location = merged or PATHS["whisper"]
    processor = WhisperProcessor.from_pretrained(
        location, language="fi", task="transcribe", local_files_only=True
    )
    processor.tokenizer.set_prefix_tokens(language="fi", task="transcribe", predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(
        location, local_files_only=True, attn_implementation="sdpa"
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train, local_files_only=True)
    elif train:
        model = get_peft_model(model, LoraConfig(**LORA))
    model.to(device)
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = "fi"
    model.generation_config.task = "transcribe"
    model.generation_config.num_beams = 1
    model.generation_config.use_cache = True
    model.train(train)
    return model, processor


def mms(device=DEVICE):
    path = PATHS["mms"]
    processor = Wav2Vec2Processor.from_pretrained(path, local_files_only=True)
    processor.tokenizer.set_target_lang("krl")
    model = Wav2Vec2ForCTC.from_pretrained(path, local_files_only=True, attn_implementation="sdpa")
    model.load_adapter("krl", local_files_only=True)
    assert model.target_lang == processor.tokenizer.target_lang == "krl"
    assert model.lm_head.out_features == len(processor.tokenizer.vocab["krl"])
    from safetensors.torch import load_file

    state = load_file(path / "adapter.krl.safetensors")
    for name, tensor in model._get_adapters().items():
        assert torch.equal(tensor.detach(), state[name]), f"krl tensor not active: {name}"
    return model.eval().to(device), processor


@torch.inference_mode()
def decode(model, processor, chunks, kind, device=DEVICE):
    x = processor(
        chunks,
        sampling_rate=RATE,
        return_tensors="pt",
        padding=True if kind == "B1" else "max_length",
        return_attention_mask=True,
    )
    x = x.to(device)
    if kind == "B1":
        y = model(**x).logits.argmax(dim=-1)
        lengths = model._get_feat_extract_output_lengths(x.attention_mask.sum(-1)).tolist()
        return processor.batch_decode([row[:n].cpu().tolist() for row, n in zip(y, lengths)])
    y = model.generate(
        **x, language="fi", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=360
    )
    return processor.batch_decode(y.cpu(), skip_special_tokens=True)


def chunks_for(audio, seconds):
    from math import ceil

    n = ceil(len(audio) / (RATE * seconds))
    return [(i * len(audio) // n, (i + 1) * len(audio) // n) for i in range(n)]


def param_counts(model, trained=False):
    return dict(
        total_params=sum(p.numel() for p in model.parameters()),
        trainable_params=sum(p.numel() for name, p in model.named_parameters() if "lora_" in name)
        if trained
        else 0,
    )
