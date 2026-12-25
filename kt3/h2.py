from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from kt2.src.common import load, sha

from .data import waveform


class CTC(nn.Module):
    def __init__(self, name, vocab, config):
        super().__init__()
        from gigaam import GigaAM
        from omegaconf import OmegaConf

        path = Path("prepared/models") / name
        if sha(path.with_suffix(".bin")) != config["models"][name][2]:
            raise ValueError(f"Incorrect SSL weights: {name}")
        cfg = load(path.with_suffix(".json"))["cfg"]["model"]["cfg"]
        cfg["preprocessor"]["_target_"] = "gigaam.preprocess.FeatureExtractor"
        cfg["encoder"]["_target_"] = "gigaam.encoder.ConformerEncoder"
        cfg["encoder"]["flash_attn"] = False
        self.ssl = GigaAM(OmegaConf.create(cfg))
        state = torch.load(path.with_suffix(".bin"), map_location="cpu", weights_only=True)
        self.ssl.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
        self.ssl.eval().requires_grad_(False)
        # На MPS с SDPA градиент уходил в бесконечность.
        for module in self.ssl.encoder.modules():
            if hasattr(module, "torch_sdpa_attn"):
                module.torch_sdpa_attn = False
        self.ssl.encoder.to("mps")
        if len(self.ssl.encoder.layers) != 16 or self.ssl.encoder.feat_out != 768:
            raise ValueError("Unexpected encoder")
        if vocab["<blank>"] != 0:
            raise ValueError("Expected blank=0")
        self.vocab = vocab
        self.letters = {v: k for k, v in vocab.items()}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config["seed"])
            self.head = nn.Linear(768, len(vocab))
        self.head.to("mps")

    def upper(self):
        return self.ssl.encoder.layers[-2:]

    def forward(self, audio):
        lengths = torch.tensor([len(x) for x in audio])
        padded = nn.utils.rnn.pad_sequence([torch.from_numpy(x) for x in audio], batch_first=True)
        features, sizes = self.ssl.preprocessor(padded, lengths)
        encoded, frames = self.ssl.encoder(features.to("mps"), sizes.to("mps"))
        logits = self.head(encoded.transpose(1, 2))
        if logits.shape[1] < frames.max().item() or frames.min().item() <= 0:
            raise ValueError("Invalid encoder lengths")
        return logits, frames.cpu()

    def loss(self, rows):
        logits, lengths = self([waveform(r) for r in rows])
        targets = [torch.tensor([self.vocab[c] for c in r["normalized_text"]]) for r in rows]
        if any(r["ctc_min_frames"] > n for r, n in zip(rows, lengths.tolist())):
            raise ValueError("Impossible CTC path")
        probs = logits.float().cpu().log_softmax(dim=-1).transpose(0, 1)
        return F.ctc_loss(
            probs,
            torch.cat(targets),
            lengths,
            torch.tensor([len(t) for t in targets]),
            blank=0,
            zero_infinity=False,
        )

    def decode(self, audio):
        logits, lengths = self(audio)
        ids = logits.argmax(dim=-1).cpu()
        return [
            "".join(self.letters[i] for i in row[:count].unique_consecutive().tolist() if i)
            for row, count in zip(ids, lengths.tolist())
        ]


def difference(wer):
    return 100 * (wer["E4"] - wer["E3"])


def hypothesis(wer):
    return dict(delta_pp=difference(wer), supported=wer["E4"] < wer["E3"])
