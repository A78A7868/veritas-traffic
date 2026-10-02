"""Fetch external traffic datasets and stage them as clips, one per camera.

Why this exists
---------------
Phase 2 and 3 ran on two cameras, and one of them carries no usable signal:
`highway_sparse` drifts by at most +/-1 across all 35 Traffic-C cells, because
4K vehicles survive degradation that erases 1080p ones. That leaves a single
informative camera, which makes the camera-level holdout promised in
docs/REPRODUCIBILITY.md impossible to honour -- and a random split instead
would leak the same camera into train and test and inflate the headline number.

So the Auditor does not get trained until there are enough cameras to hold some
out. This script supplies them.

Sources
-------
UA-DETRAC    100 sequences over 24 fixed camera locations, 960x540 at 25fps.
             This is the camera diversity the holdout needs.
AAU RainSnow 22 sequences from 7 urban intersections in real rain and snow.
             This is the only route to RQ2 -- whether an Auditor trained on
             synthetic corruption transfers to genuine weather. Synthetic fog
             is not fog, and until this lands that question is unanswerable.

Both are research / non-commercial. They are fetched from their original
sources and never redistributed through this repo; see docs/ETHICS.md.

Staging
-------
UA-DETRAC ships numbered JPEG frames rather than video. Each sequence is
transcoded once to MP4 so the rest of the system needs no special case: the
pipeline, the slit scan and the sweeps all take a clip path and nothing else.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data" / "clips"
STAGE = ROOT / "data" / "external"

DATASETS = {
    "ua-detrac": "bratjay/ua-detrac-orig",
    "rainsnow": "aalborguniversity/aau-rainsnow",
}

# AAU RainSnow ships two streams per sequence. cam1 is RGB, cam2 is thermal --
# verified by chroma, not by assuming the numbering: cam1 measures 23.6 mean
# channel separation, cam2 exactly 0.0. YOLOv11 is RGB-trained, so cam2 is
# ignored. (A thermal arm would be a genuinely interesting extension, but it
# would need a different detector and is out of scope.)
RAINSNOW_RGB = "cam1.mkv"

CREDENTIAL_HELP = """
Kaggle credentials are required and were not found.

Kaggle offers two schemes on Settings -> API. Either works here.

  Legacy API Credentials (simplest -- recommended)
    1. click "Create Legacy API Key"; a kaggle.json downloads
    2. mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
    3. chmod 600 ~/.kaggle/kaggle.json
    It is a file, so it persists across shells and background runs.

  API Tokens (what Kaggle recommends)
    1. give the token a name and click Generate; copy the token string
    2. write it to a file, which survives across shells:
         mkdir -p ~/.kaggle
         echo <token> > ~/.kaggle/access_token
         chmod 600 ~/.kaggle/access_token
    Or export KAGGLE_API_TOKEN=<token>, but then add it to ~/.zshrc, or
    background runs started from another shell will not see it.

Both datasets are hosted on Kaggle; the Aalborg page for RainSnow redirects
there too, so there is no auth-free mirror to fall back to.
"""


def have_credentials() -> bool:
    """Accept any scheme kagglehub 1.x understands, so either Kaggle flow works.

    The file paths are the ones kagglesdk.kaggle_env.get_access_token_from_env
    probes, checked here so the script fails with setup instructions rather than
    part-way through a multi-GB download.
    """
    import os

    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    kaggle_dir = Path.home() / ".kaggle"
    return any(
        (kaggle_dir / name).exists()
        for name in ("kaggle.json", "access_token", "access_token.txt")
    )


def download(slug: str) -> Path:
    import kagglehub

    print(f"fetching {slug} (first run downloads several GB)", flush=True)
    return Path(kagglehub.dataset_download(slug))


def find_frame_sequences(root: Path, min_frames: int = 300) -> list[Path]:
    """Directories holding a numbered image sequence -- one per camera sequence."""
    found: list[Path] = []
    for directory in sorted(p for p in root.rglob("*") if p.is_dir()):
        images = sorted(directory.glob("*.jpg")) or sorted(directory.glob("*.png"))
        if len(images) >= min_frames:
            found.append(directory)
    return found


def transcode(sequence: Path, target: Path, fps: float = 25.0, limit: int | None = None) -> bool:
    """Encode one numbered frame sequence to MP4. Skips if the target exists."""
    if target.exists():
        print(f"have    {target.relative_to(ROOT)}")
        return True
    images = sorted(sequence.glob("*.jpg")) or sorted(sequence.glob("*.png"))
    if not images:
        return False
    if limit:
        images = images[:limit]
    first = cv2.imread(str(images[0]))
    if first is None:
        return False
    h, w = first.shape[:2]
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for path in images:
            frame = cv2.imread(str(path))
            if frame is not None:
                writer.write(frame)
    finally:
        writer.release()
    print(f"staged  {target.relative_to(ROOT)}  {w}x{h}  {len(images)} frames")
    return True


def stage_rainsnow(
    root: Path, max_cameras: int, max_sequences_per_camera: int = 2
) -> list[tuple[str, Path]]:
    """Stage RGB clips from AAU RainSnow, one entry per (location, sequence).

    The `camera_id` is the **location**, not the sequence. Ringvej-1, -2 and -3
    are three recordings of one physical intersection, and calling them three
    cameras would leak the same camera into both sides of a leave-one-camera-out
    split -- precisely the inflation the holdout exists to prevent. There are 7
    locations here, so 7 cameras, whatever the sequence count.
    """
    staged: list[tuple[str, Path]] = []
    locations = sorted(
        d for d in root.iterdir() if d.is_dir() and d.name.lower() != "aaurainsnow"
    )
    for location in locations[:max_cameras]:
        sequences = sorted(d for d in location.iterdir() if d.is_dir())
        for sequence in sequences[:max_sequences_per_camera]:
            source = sequence / RAINSNOW_RGB
            if not source.exists():
                continue
            target = CLIPS / f"rainsnow_{sequence.name.lower()}.mp4"
            if not target.exists():
                shutil.copy2(source, target)
            staged.append((location.name.lower(), target))
            print(f"staged  {target.relative_to(ROOT)}  camera={location.name.lower()}")
    return staged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument(
        "--max-cameras", type=int, default=6, help="Sequences to stage per dataset."
    )
    parser.add_argument("--max-frames", type=int, default=1500, help="Frames per staged clip.")
    parser.add_argument(
        "--sequences-per-camera", type=int, default=2, help="RainSnow clips per location."
    )
    parser.add_argument("--keep-raw", action="store_true", help="Keep the unpacked download.")
    args = parser.parse_args()

    if not have_credentials():
        raise SystemExit(CREDENTIAL_HELP)

    CLIPS.mkdir(parents=True, exist_ok=True)
    manifest: list[tuple[str, Path]] = []

    for name in args.datasets:
        root = download(DATASETS[name])
        if name == "rainsnow":
            manifest += stage_rainsnow(root, args.max_cameras, args.sequences_per_camera)
            continue
        sequences = find_frame_sequences(root)
        print(f"{name}: {len(sequences)} sequences found, staging {args.max_cameras}")
        for sequence in sequences[: args.max_cameras]:
            camera = f"{name}_{sequence.name}".replace(" ", "_").lower()
            target = CLIPS / f"{camera}.mp4"
            if transcode(sequence, target, limit=args.max_frames):
                manifest.append((camera, target))
        if not args.keep_raw and STAGE.exists():
            shutil.rmtree(STAGE, ignore_errors=True)

    cameras = sorted({camera for camera, _ in manifest})
    print(
        f"\n{len(manifest)} clips staged from {len(cameras)} cameras "
        f"in {CLIPS.relative_to(ROOT)}"
    )
    print(f"cameras: {', '.join(cameras)}")
    manifest_path = CLIPS / "manifest.csv"
    manifest_path.write_text(
        "camera_id,clip\n" + "".join(f"{c},{p.name}\n" for c, p in sorted(manifest))
    )
    print(f"manifest: {manifest_path.relative_to(ROOT)}")
    print("next: scripts/scene_ruler.py to place a counting line on each")


if __name__ == "__main__":
    main()
