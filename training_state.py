"""Epoch-boundary checkpoints. RNG serialization follows the archived F3 trainer."""
import os
import random
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from checkpoint_io import load_model_state


def capture_transform_rng(transform):
    if transform is None:
        return None
    # Record existing randomness; do not set a seed or change flip behavior.
    result = {'class': type(transform).__name__}
    if hasattr(transform, 'random_generator'):
        result['numpy'] = transform.random_generator.bit_generator.state
    if hasattr(transform, 'py_random'):
        result['python'] = transform.py_random.getstate()
    if hasattr(transform, 'transforms'):
        result['children'] = [capture_transform_rng(t) for t in transform.transforms]
    return result


def restore_transform_rng(transform, state):
    if state is None:
        return
    if transform is None or type(transform).__name__ != state['class']:
        raise ValueError('Augmentation structure changed since checkpoint')
    if 'numpy' in state:
        transform.random_generator.bit_generator.state = state['numpy']
    if 'python' in state:
        transform.py_random.setstate(state['python'])
    if 'children' in state:
        if len(transform.transforms) != len(state['children']):
            raise ValueError('Augmentation child count changed')
        for child, child_state in zip(transform.transforms, state['children']):
            restore_transform_rng(child, child_state)


def capture_rng(train_loader, val_loader):
    np_state = np.random.get_state()
    result = {
        'python': random.getstate(),
        'numpy': {'algorithm': np_state[0], 'keys': np_state[1].tolist(),
                  'pos': np_state[2], 'has_gauss': np_state[3], 'cached_gaussian': np_state[4]},
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'loaders': {},
    }
    for name, loader in [('train', train_loader), ('val', val_loader)]:
        # The existing loaders do not persist workers. Each epoch forks fresh
        # workers from the parent dataset, so this parent augmentation state
        # plus loader/global RNG reproduces the next epoch after resume.
        if loader.persistent_workers:
            raise ValueError('Persistent worker RNG is not covered by this checkpoint format')
        result['loaders'][name] = {
            'generator': loader.generator.get_state() if loader.generator is not None else None,
            'augmentation': capture_transform_rng(loader.dataset.album_transform),
        }
    return result


def restore_rng(state, train_loader, val_loader):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n['algorithm'], np.asarray(n['keys'], dtype=np.uint32),
                         n['pos'], n['has_gauss'], n['cached_gaussian']))
    torch.set_rng_state(state['torch_cpu'].cpu())
    if state['torch_cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state['torch_cuda']])
    for name, loader in [('train', train_loader), ('val', val_loader)]:
        saved = state['loaders'][name]
        if saved['generator'] is not None:
            if loader.generator is None:
                raise ValueError(f'{name} loader generator missing')
            loader.generator.set_state(saved['generator'].cpu())
        restore_transform_rng(loader.dataset.album_transform, saved['augmentation'])


def save_training(path, model, optimizer, scheduler, scaler, loaders, config, epoch,
                  best, reference, patience):
    state = dict(epoch=epoch, miou=float(best), best_val_miou=float(best),
                 early_stopping_reference_miou=float(reference), patience_counter=patience,
                 model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                 scheduler_state_dict=scheduler.state_dict(), scaler_state_dict=scaler.state_dict(),
                 rng_state=capture_rng(*loaders), config=config,
                 parameter_requires_grad={k: p.requires_grad for k, p in model.named_parameters()})
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
    try:
        torch.save(state, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def resume_training(path, model, optimizer, scheduler, scaler, loaders, config):
    state = torch.load(path, map_location="cpu", weights_only=True)
    saved = dict(state.get("config", {}))
    # Archived F3 runs record the split hash under the original machine's path.
    hashes = state.get("provenance", {}).get("sha256", {})
    if saved.get("split_path") in hashes:
        saved.setdefault("split_sha256", hashes[saved["split_path"]])
    for key, value in config.items():
        if key in saved and saved[key] != value:
            raise ValueError(f"Resume setting {key}: saved {saved[key]!r}, requested {value!r}")
    load_model_state(model, state, parihaka_sdp=config["dataset"] == "parihaka" and config["decoder_mode"] == "SDP")
    # Restore scheduled LayerMix flags. Other parameters retain the constructor's
    # PEFT/frozen policy, including when loading older Naive checkpoints.
    if config["decoder_mode"] == "SDP":
        saved_flags = state.get("parameter_requires_grad", {})
        for branch, start in (("shallow", 5), ("deep", 10)):
            name = f"decoder.mix_{branch}.logits"
            parameter = model.get_parameter(name)
            parameter.requires_grad_(saved_flags.get(name, state["epoch"] >= start))
    try:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    except ValueError as exc:
        raise ValueError("Checkpoint optimizer groups differ from this training configuration. "
                         "Check the decoder, freeze mode and historical optimizer before resuming.") from exc
    scheduler.load_state_dict(state["scheduler_state_dict"])
    if "scaler_state_dict" in state:
        scaler.load_state_dict(state["scaler_state_dict"])
    if "rng_state" in state:
        restore_rng(state["rng_state"], *loaders)
    absent = [k for k in ("scaler_state_dict", "rng_state", "patience_counter") if k not in state]
    if absent:
        warnings.warn(f"Legacy checkpoint lacks {absent}. Continuing with fresh state for these fields.")
    best = float(state["best_val_miou"] if "best_val_miou" in state else state["miou"])
    return (int(state["epoch"]) + 1, best,
            float(state.get("early_stopping_reference_miou", best)), int(state.get("patience_counter", 0)))
