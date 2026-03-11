from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SHARED_FILE = ROOT / "opencv_playground_shared.py"
ASSET_SOURCES = [
    ROOT / "assets" / "uretim_hatti.jpg",
    ROOT / "assets" / "uretim_hatti.png",
]
NOTEBOOK_TARGETS = {
    "opencv-playground-00-pixel-numpy.ipynb": ROOT / "nb00" / "opencv-playground-00-pixel-numpy.ipynb",
    "opencv-playground-01-image-color-blur.ipynb": ROOT / "nb01" / "opencv-playground-01-image-color-blur.ipynb",
    "opencv-playground-02-roi-hsv-morphology.ipynb": ROOT / "nb02" / "opencv-playground-02-roi-hsv-morphology.ipynb",
    "opencv-playground-03-edges-contours.ipynb": ROOT / "nb03" / "opencv-playground-03-edges-contours.ipynb",
}
SHARED_TARGETS = [
    ROOT / "nb00" / "opencv_playground_shared.py",
    ROOT / "nb01" / "opencv_playground_shared.py",
    ROOT / "nb02" / "opencv_playground_shared.py",
    ROOT / "nb03" / "opencv_playground_shared.py",
    ROOT / "shared-dataset" / "opencv_playground_shared.py",
]
ASSET_TARGETS = [
    ROOT / "nb00" / "assets" / "uretim_hatti.jpg",
    ROOT / "nb00" / "assets" / "uretim_hatti.png",
    ROOT / "nb01" / "assets" / "uretim_hatti.jpg",
    ROOT / "nb01" / "assets" / "uretim_hatti.png",
    ROOT / "nb02" / "assets" / "uretim_hatti.jpg",
    ROOT / "nb02" / "assets" / "uretim_hatti.png",
    ROOT / "nb03" / "assets" / "uretim_hatti.jpg",
    ROOT / "nb03" / "assets" / "uretim_hatti.png",
    ROOT / "shared-dataset" / "assets" / "uretim_hatti.jpg",
    ROOT / "shared-dataset" / "assets" / "uretim_hatti.png",
]


def ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Eksik dosya: {path}")


def copy_if_needed(src: Path, dst: Path, check_only: bool) -> tuple[bool, str]:
    ensure_exists(src)
    dst.parent.mkdir(parents=True, exist_ok=True)

    same = dst.exists() and filecmp.cmp(src, dst, shallow=False)
    if same:
        return True, f"OK   {dst.relative_to(ROOT)}"

    if check_only:
        return False, f"DIFF {dst.relative_to(ROOT)}"

    shutil.copy2(src, dst)
    return False, f"SYNC {dst.relative_to(ROOT)}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync root notebooks and shared module into Kaggle publish folders.")
    parser.add_argument("--check", action="store_true", help="Only report drift without copying files.")
    args = parser.parse_args()

    messages: list[str] = []
    drift_found = False

    ensure_exists(SHARED_FILE)
    for asset_src in ASSET_SOURCES:
        ensure_exists(asset_src)

    for notebook_name, target in NOTEBOOK_TARGETS.items():
        src = ROOT / notebook_name
        ok, message = copy_if_needed(src, target, check_only=args.check)
        messages.append(message)
        drift_found = drift_found or not ok

    for target in SHARED_TARGETS:
        ok, message = copy_if_needed(SHARED_FILE, target, check_only=args.check)
        messages.append(message)
        drift_found = drift_found or not ok

    for src in ASSET_SOURCES:
        matching_targets = [target for target in ASSET_TARGETS if target.name == src.name]
        for target in matching_targets:
            ok, message = copy_if_needed(src, target, check_only=args.check)
            messages.append(message)
            drift_found = drift_found or not ok

    for message in messages:
        print(message)

    if args.check and drift_found:
        print("\nDrift bulundu. Senkron icin `python scripts/sync_kaggle_assets.py` calistirin.")
        return 1

    if args.check:
        print("\nTum publish dosyalari senkron.")
    else:
        print("\nSenkron tamamlandi.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
