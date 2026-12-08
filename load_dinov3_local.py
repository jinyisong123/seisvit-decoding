from pathlib import Path
import sys

import torch
# The reference upstream wheel omits its hub namespace. Prefer the documented
# source checkout, which contains the official backbone factories.
source = Path(__file__).resolve().parent / "third_party" / "dinov3"
if (source / "dinov3" / "hub" / "backbones.py").is_file():
    sys.path.insert(0, str(source))
try:
    from dinov3.hub import backbones
except ModuleNotFoundError as exc:
    if exc.name not in ("dinov3", "dinov3.hub", "dinov3.hub.backbones"):
        raise
    raise ModuleNotFoundError("DINOv3 hub is missing. Follow the pinned source checkout in README.md.") from exc


def load_dinov3_from_local(model_name="dinov3_vitl16", weights_path=None):
    if not weights_path or not Path(weights_path).is_file():
        raise FileNotFoundError(f"Supply the local DINOv3 pretrained .pth file: {weights_path}")
    factory = getattr(backbones, model_name, None)
    if not callable(factory):
        raise ValueError(f"Unknown DINOv3 backbone: {model_name}")
    model = factory(pretrained=False)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    # SAT-493M also stores a local-crop training norm absent from the inference backbone.
    expected = model.state_dict()
    for name in ("local_cls_norm.weight", "local_cls_norm.bias"):
        if name not in expected:
            state.pop(name, None)
    model.load_state_dict(state, strict=True)
    return model
