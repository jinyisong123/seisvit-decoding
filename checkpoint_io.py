"""Strict model loading and the device settings used for published SDP inference."""
from pathlib import Path

import torch


def check_sdp_config(checkpoint, path, dataset, *, fuse_at=8, p16_only=False):
    # The original Parihaka files have no config. Published filenames identify the survey.
    config = checkpoint.get("config", {})
    if config.get("decoder_mode", "SDP") != "SDP":
        raise ValueError("The checkpoint configuration does not describe an SDP model")
    for key, expected in (("sdp_fuse_at", fuse_at), ("p16_only", p16_only)):
        if key in config and config[key] != expected:
            raise ValueError(f"Checkpoint {key}={config[key]!r}, requested {expected!r}")
    stated = config.get("dataset")
    filename = Path(path).name.lower()
    named = next((s for s in ("f3", "parihaka") if filename.startswith(f"sdp_{s}_seed")), None)
    for survey in (stated, named):
        if survey and survey.lower() != dataset:
            raise ValueError(f"Checkpoint identifies the {survey} survey; requested {dataset}")


def load_model_state(model, checkpoint, *, strict=True, parihaka_sdp=False):
    state = checkpoint.get("model_state_dict", checkpoint)
    renamed = 0
    if parihaka_sdp:
        state = state.copy()
        for old in [key for key in state if key.startswith("decoder.refine_p8.")]:
            new = "decoder.refine." + old.removeprefix("decoder.refine_p8.")
            if new in state:
                raise ValueError(f"Checkpoint contains both {old!r} and {new!r}")
            state[new] = state.pop(old)
            renamed += 1
    keys = model.load_state_dict(state, strict=strict)
    rename_info = f" renamed={renamed}" if parihaka_sdp else ""
    print(f"[load] strict={strict}{rename_info} missing={keys.missing_keys} unexpected={keys.unexpected_keys}")
    return keys


def load_evaluation_state(model, checkpoint, decoder, *, parihaka=False):
    state = checkpoint.get("model_state_dict", checkpoint)
    aux = {"decoder.aux_head.weight", "decoder.aux_head.bias"}
    if decoder == "baseline_fpn" and aux.isdisjoint(state):
        # Older FPN runs omitted this training-only head. Evaluation reads main logits.
        keys = load_model_state(model, checkpoint, strict=False)
        if set(keys.missing_keys) != aux or keys.unexpected_keys:
            raise RuntimeError(f"Legacy FPN permits only the absent auxiliary head: {keys}")
        return keys
    return load_model_state(model, checkpoint, parihaka_sdp=parihaka and decoder == "SDP")


def set_sdp_precision(dataset):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = dataset == "parihaka"


def _cpu_features(module, inputs):
    features, *rest = inputs
    return ([feature.cpu() for feature in features], *rest)


def place_sdp(model, device, cpu_decoder=False):
    if cpu_decoder and torch.device(device).type == "cuda":
        model.encoder.to(device)
        model.decoder.cpu()
        model.decoder.register_forward_pre_hook(_cpu_features)
    else:
        model.to(device)
    return model
