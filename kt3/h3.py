from .h1 import load_model


def full_whisper():
    model, processor = load_model("E2")
    model.requires_grad_(True)
    model.train()
    return model, processor


def difference(wer):
    return 100 * (wer["E1"] - wer["E2"])


def hypothesis(wer, params):
    delta = difference(wer)
    return dict(
        delta_pp=delta,
        lora_params=params["E1"],
        full_params=params["E2"],
        supported=delta <= 2 and params["E1"] < params["E2"],
    )
