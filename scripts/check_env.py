from __future__ import annotations
import importlib
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

REQUIRED_LOCAL_MODULES = [
    "losses",
    "load_dinov3_local",
    "model_seismic_FPN",
    "model_bridgenet",
    "seismic_train_baseline",
]

def main():
    missing = []
    for m in REQUIRED_LOCAL_MODULES:
        try:
            importlib.import_module(m)
        except Exception as e:
            missing.append((m, str(e)))
    if not missing:
        print("[OK] All required local modules are importable.")
        return
    print("[WARN] Some required local modules are missing or failed to import:")
    for m, err in missing:
        print(f"  - {m}: {err}")
    print("\nIf you have these files in your local project, copy them into the repo root (same level as Function.py).")

if __name__ == "__main__":
    main()
