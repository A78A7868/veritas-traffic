"""Fetch model weights and sample clips.

Run once, with network. After this the whole system -- CLI, experiments, GUI --
runs airgapped, which is the deployment claim the paper makes. Nothing fetched
here is committed to git.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"
CLIPS_DIR = ROOT / "data" / "clips"

DEFAULT_MODELS = ["yolo11n.pt", "yolo11s.pt"]


def fetch_weights(models: list[str]) -> None:
    from ultralytics import YOLO

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    for name in models:
        target = WEIGHTS_DIR / name
        if target.exists():
            print(f"have    {target.relative_to(ROOT)}")
            continue
        YOLO(name)  # triggers the download into the ultralytics cache / cwd
        for candidate in (Path.cwd() / name, Path.home() / name):
            if candidate.exists():
                shutil.move(str(candidate), target)
                break
        print(f"fetched {target.relative_to(ROOT)}" if target.exists() else f"check   {name}")


def fetch_clips() -> None:
    """Public sample traffic clips, used for smoke tests and the first scene profiles."""
    from supervision.assets import VideoAssets, download_assets

    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    for asset in (VideoAssets.VEHICLES, VideoAssets.VEHICLES_2):
        target = CLIPS_DIR / asset.value
        if target.exists():
            print(f"have    {target.relative_to(ROOT)}")
            continue
        download_assets(asset)
        downloaded = cwd / asset.value
        if downloaded.exists():
            shutil.move(str(downloaded), target)
        status = "fetched" if target.exists() else "check  "
        print(f"{status} {target.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--skip-clips", action="store_true")
    args = parser.parse_args()
    fetch_weights(args.models)
    if not args.skip_clips:
        fetch_clips()


if __name__ == "__main__":
    main()
