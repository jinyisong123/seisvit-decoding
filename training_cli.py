"""Shared arguments for the two existing training loops."""
import argparse
import hashlib
from pathlib import Path


def train_args(dataset, base, argv=None):
    f3 = dataset == "f3"
    ext = "npy" if f3 else "npz"
    parser = argparse.ArgumentParser(description=f"Train a decoder on the fixed {dataset} split.")
    parser.add_argument(f"--image_{ext}", dest="image", type=Path,
                        default=base / "data" / dataset / ("F3_train_seismic.npy" if f3 else "parihaka_data_train.npz"))
    parser.add_argument(f"--label_{ext}", dest="label", type=Path,
                        default=base / "data" / dataset / ("F3_train_labels.npy" if f3 else "parihaka_labels_train.npz"))
    parser.add_argument("--pretrained", type=Path, default=base / "weight/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
    parser.add_argument("--split_npz", type=Path, default=base / "splits" / dataset /
                        ("f3_splits.npz" if f3 else "splits_current_run.npz"))
    parser.add_argument("--output_dir", type=Path, default=base / "outputs" / dataset)
    parser.add_argument("--decoder", choices=("SDP", "naive", "baseline_fpn", "sum_p8", "segformer", "mla", "aspp"),
                        default="SDP")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, default=3407)
    group.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=8 if f3 else 2)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr_enc", type=float, default=1e-5)
    parser.add_argument("--lr_dec", type=float, default=4e-4)
    parser.add_argument("--lr_lora", type=float, default=4e-4)
    parser.add_argument("--sdp_fuse_at", type=int, default=8, choices=(4, 8, 16))
    parser.add_argument("--p16_only", action="store_true")
    parser.add_argument("--linear_probe", action="store_true", help="Freeze the entire Naive encoder")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    args.seeds = args.seeds or [args.seed]
    if args.linear_probe and args.decoder != "naive":
        parser.error("--linear_probe requires --decoder naive")
    if (args.p16_only or args.sdp_fuse_at != 8) and args.decoder != "SDP":
        parser.error("Fusion options apply to SDP only")
    if args.resume and len(args.seeds) != 1:
        parser.error("Choose one seed when resuming a checkpoint")
    if min(args.epochs, args.batch_size) < 1 or args.num_workers < 0:
        parser.error("epochs and batch_size must be positive, num_workers must be nonnegative")
    for field in ("split_npz", "pretrained", "image", "label", "resume"):
        path = getattr(args, field)
        if path is not None and not path.is_file():
            parser.error(f"{field} file not found: {path}")
    return args


def run_settings(dataset, seed, decoder, split, probe, fuse_at, p16_only, epochs,
                 batch_size, accumulation_steps, lr_enc, lr_dec, lr_lora, wd_lora, num_workers):
    return dict(dataset=dataset, seed=seed, decoder_mode=decoder, linear_probe=probe, sdp_fuse_at=fuse_at,
                p16_only=p16_only, split_sha256=hashlib.sha256(Path(split).read_bytes()).hexdigest(),
                epochs=epochs, batch_size=batch_size, accumulation_steps=accumulation_steps, num_workers=num_workers,
                lr_encoder=lr_enc, lr_decoder=lr_dec, lr_lora=lr_lora, wd_lora=wd_lora)
