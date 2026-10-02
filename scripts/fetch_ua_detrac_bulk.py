"""Download the UA-DETRAC archive and extract only the sequences we need.

Why not the per-file API
------------------------
Kaggle rate-limits individual file downloads at roughly 90-100 files. A run
pulling 900 frames retrieved 91 before every retry began failing, then stalled
entirely with six workers asleep in backoff. Per-file fetching cannot build a
clip of useful length, whatever the concurrency or retry policy.

Why not plain kagglehub
-----------------------
`dataset_download` downloads the 9.91 GB archive and then extracts *all* of it,
so peak usage is roughly 20 GB. There is no public option to extract
selectively.

So `_extract_archive` is replaced for the duration of the call. The download,
caching and archive cleanup all proceed through kagglehub as normal; only the
extraction step is narrowed to the handful of sequences wanted. Peak usage
becomes the archive plus a few hundred MB.

Patching a private function is fragile, and it is done here rather than
reimplementing the download because the alternative -- hand-rolling
authentication, resume and caching -- is more fragile still. The patch is scoped
to one call and restored in a finally block, and it fails loudly if the function
disappears in a future version.
"""

from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data" / "clips"
SLUG = "bratjay/ua-detrac-orig"
PREFIX = "DETRAC-Images/DETRAC-Images"

# One busy sequence per distinct camera. Cameras were identified by grouping
# probe frames on background similarity, not by sequence number: MVI_20032 and
# MVI_20033 are the same camera, as are MVI_20061/62/64/65. Each of these probe
# frames holds 24-27 vehicles.
DEFAULT_SEQUENCES = ["MVI_20011", "MVI_20032", "MVI_20035", "MVI_20061"]


def wanted(name: str, sequences: list[str], frames: int) -> bool:
    parts = name.split("/")
    if len(parts) < 2 or not parts[-1].endswith(".jpg"):
        return False
    sequence = parts[-2]
    if sequence not in sequences:
        return False
    try:
        index = int(parts[-1].removeprefix("img").removesuffix(".jpg"))
    except ValueError:
        return False
    return 1 <= index <= frames


def selective_extract(archive_path: str, out_path: str, sequences: list[str], frames: int) -> None:
    Path(out_path).mkdir(parents=True, exist_ok=True)
    kept = 0
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.namelist():
                if wanted(member, sequences, frames):
                    archive.extract(member, out_path)
                    kept += 1
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path) as archive:
            for member in archive:
                if member.isfile() and wanted(member.name, sequences, frames):
                    archive.extract(member, out_path, filter="data")
                    kept += 1
    else:
        raise SystemExit("unsupported archive type")
    print(f"extracted {kept} frames for {len(sequences)} sequences", flush=True)


def transcode(sequence_dir: Path, target: Path, fps: float = 25.0) -> bool:
    images = sorted(sequence_dir.glob("img*.jpg"))
    if len(images) < 50:
        print(f"skip    {sequence_dir.name} ({len(images)} frames)")
        return False
    first = cv2.imread(str(images[0]))
    if first is None:
        return False
    h, w = first.shape[:2]
    CLIPS.mkdir(parents=True, exist_ok=True)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", nargs="*", default=DEFAULT_SEQUENCES)
    parser.add_argument("--frames", type=int, default=1200)
    args = parser.parse_args()

    import kagglehub
    from kagglehub import http_resolver

    if not hasattr(http_resolver, "_extract_archive"):
        raise SystemExit(
            "kagglehub.http_resolver._extract_archive is gone; this patch needs updating"
        )

    original = http_resolver._extract_archive
    http_resolver._extract_archive = lambda a, o: selective_extract(
        a, o, args.sequences, args.frames
    )
    try:
        print(f"downloading {SLUG} (9.91 GB), extracting only {args.sequences}", flush=True)
        root = Path(kagglehub.dataset_download(SLUG))
    finally:
        http_resolver._extract_archive = original

    staged = []
    for i, sequence in enumerate(args.sequences, 1):
        directory = root / PREFIX / sequence
        if not directory.exists():
            print(f"missing {sequence} in {root}")
            continue
        camera = f"detrac_cam{i:02d}"
        if transcode(directory, CLIPS / f"uadetrac_{sequence.lower()}.mp4"):
            staged.append((camera, sequence))

    manifest = CLIPS / "manifest_uadetrac.csv"
    manifest.write_text(
        "camera_id,clip\n" + "".join(f"{c},uadetrac_{s.lower()}.mp4\n" for c, s in staged)
    )
    print(f"\n{len(staged)} clips from {len(staged)} cameras -> {manifest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
