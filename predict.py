"""Predict paper SDP facies on one unlabeled depth/time-by-horizontal seismic section."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from checkpoint_io import check_sdp_config, load_model_state, place_sdp, set_sdp_precision
from Function import build_FPN_model
from preprocessing import AmplitudeTransform, CANVAS, CLASS_NAMES, PARIHAKA_RANGE, pad_section


# Display colors only. Class ID is the index, starting at zero.
PALETTE = np.array([(51, 63, 101), (71, 126, 177), (91, 178, 151),
                    (237, 202, 90), (213, 121, 76), (156, 75, 119)], dtype=np.uint8)


def amplitude_range(dataset, volume, supplied):
    if dataset == "parihaka":
        if volume is not None or supplied is not None:
            raise ValueError("Parihaka uses its fixed training amplitude range")
        return (*PARIHAKA_RANGE, "Parihaka training range")
    if supplied is not None:
        low, high = supplied
        source = "supplied F3 volume statistics"
    elif volume is not None:
        data = np.load(volume, mmap_mode="r", allow_pickle=False)
        if data.ndim != 3 or not np.issubdtype(data.dtype, np.number) or np.iscomplexobj(data):
            raise ValueError("F3 statistics require a real 3-D seismic volume in .npy format")
        low, high = np.inf, -np.inf
        for slab in data:
            x = np.asarray(slab, dtype=np.float32)
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite amplitude in F3 volume")
            low, high = min(low, float(x.min())), max(high, float(x.max()))
        source = str(volume)
    else:
        raise ValueError("F3 requires --volume or --amplitude_range MIN MAX from the entire source test volume")
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("Amplitude MIN and MAX must be finite and MIN < MAX")
    return float(np.float32(low)), float(np.float32(high)), source


def write_images(folder, section, prediction, names):
    colored = Image.fromarray(PALETTE[prediction])
    colored.save(folder / "facies.png")
    lo, hi = np.percentile(section, (1, 99))
    grey = np.uint8(255 * np.clip((section - lo) / max(float(hi - lo), 1e-8), 0, 1))
    h, w = section.shape
    canvas = Image.new("RGB", (max(2 * w, 480), h + 90), "white")
    canvas.paste(Image.fromarray(grey), (0, 22))
    canvas.paste(colored, (w, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 3), "Seismic amplitude (display P1-P99)", fill="black")
    draw.text((w + 4, 3), "SDP facies", fill="black")
    for i, name in enumerate(names):
        x = (i % 3) * (canvas.width // 3) + 4
        y = h + 32 + (i // 3) * 20
        draw.rectangle((x, y, x + 11, y + 11), fill=tuple(PALETTE[i].tolist()))
        draw.text((x + 15, y), f"{i} {name}", fill="black")
    canvas.save(folder / "comparison.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--dataset", choices=CANVAS, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    stats = parser.add_mutually_exclusive_group()
    stats.add_argument("--amplitude_range", nargs=2, type=float, metavar=("MIN", "MAX"))
    stats.add_argument("--volume", type=Path, help="F3 source seismic volume, in .npy format")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu_decoder", action="store_true", help="Use a GPU encoder and CPU decoder on Parihaka")
    args = parser.parse_args(argv)
    if args.cpu_decoder and args.dataset != "parihaka":
        parser.error("--cpu_decoder is a Parihaka reference setting")
    try:
        low, high, source = amplitude_range(args.dataset, args.volume, args.amplitude_range)
    except ValueError as exc:
        parser.error(str(exc))
    raw = np.load(args.input, allow_pickle=False)
    if raw.ndim != 2 or not raw.size or raw.dtype.kind not in "fiu":
        parser.error("--input must contain one nonempty, real 2-D amplitude array")
    section = np.asarray(raw, dtype=np.float32)
    if not np.isfinite(section).all():
        parser.error("input contains nonfinite amplitudes")
    canvas, pads = pad_section(section, CANVAS[args.dataset])
    x = AmplitudeTransform(low, high)(canvas).unsqueeze(0)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA device unavailable")
    set_sdp_precision(args.dataset)
    model = build_FPN_model(6, "dinov3_vitl16", args.pretrained)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    check_sdp_config(state, args.ckpt, args.dataset)
    load_model_state(model, state, parihaka_sdp=args.dataset == "parihaka")
    del state
    place_sdp(model, device, args.cpu_decoder).eval()
    with torch.inference_mode():
        mask = model(x.to(device))["main"].argmax(1)[0].to(torch.uint8).cpu().numpy()
    top, _, left, _ = pads
    h, w = section.shape
    prediction = mask[top:top+h, left:left+w]
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "prediction.npy", prediction)
    names = CLASS_NAMES[args.dataset]
    write_images(args.output, section, prediction, names)
    info = dict(dataset=args.dataset, input=str(args.input), checkpoint=str(args.ckpt),
                pretrained=str(args.pretrained), input_shape=[h, w], output_shape=list(prediction.shape),
                canvas=list(canvas.shape), padding_top_bottom_left_right=list(pads), patch_size=16,
                amplitude_range=[low, high], statistics_source=source, device=str(device),
                decoder_device=str(next(model.decoder.parameters()).device), torch_version=str(torch.__version__),
                tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
                class_names=names, palette_rgb=PALETTE.tolist(), prediction_dtype=str(prediction.dtype))
    (args.output / "inference.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
