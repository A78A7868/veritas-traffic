"""Fetch UA-DETRAC selectively, identifying cameras by background rather than by id.

Two problems make the bulk download the wrong approach.

**Size.** The archive is 9.91 GB and kagglehub extracts after downloading, so
peak usage is roughly double. There is nowhere near that much room, and the
directory-prefix download that would avoid it returns 404 -- only single files
can be fetched. So frames are pulled individually, which is slower but bounded.

**Camera identity.** UA-DETRAC's 100 sequences come from 24 locations, so
several sequences share a physical camera. Treating each sequence as its own
camera would put the same camera on both sides of a leave-one-camera-out split
and inflate the result -- the exact failure the holdout exists to prevent, and
the one avoided for RainSnow by keying on location rather than recording.

The dataset does not ship a sequence-to-location map, so one is derived: pull a
single probe frame per sequence, blur and downscale it, and group sequences
whose backgrounds match. Fixed traffic cameras have near-identical backgrounds
across recordings and very different ones across sites, so this separates
cleanly. One sequence is then kept per group, and the group id becomes the
camera id.

Grouping by evidence is slower than trusting the numbering, but a holdout built
on an assumption is worth nothing.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data" / "clips"
SLUG = "bratjay/ua-detrac-orig"
PREFIX = "DETRAC-Images/DETRAC-Images"


def discover_sequences(max_pages: int = 60, page_size: int = 200) -> list[str]:
    """Page the file listing until the sequence set stops growing."""
    from kagglesdk import KaggleClient
    from kagglesdk.datasets.types.dataset_api_service import ApiListDatasetFilesRequest

    owner, slug = SLUG.split("/")
    found: set[str] = set()
    token = None
    with KaggleClient() as client:
        for _ in range(max_pages):
            request = ApiListDatasetFilesRequest()
            request.owner_slug, request.dataset_slug = owner, slug
            request.page_size = page_size
            if token:
                request.page_token = token
            response = client.datasets.dataset_api_client.list_dataset_files(request)
            files = getattr(response, "dataset_files", []) or []
            for entry in files:
                parts = getattr(entry, "name", "").split("/")
                if len(parts) >= 3 and parts[-2].startswith("MVI_"):
                    found.add(parts[-2])
            token = getattr(response, "next_page_token", None)
            if not token or not files:
                break
    return sorted(found)


def fetch_file(remote: str, tries: int = 5) -> Path | None:
    """Fetch one file, retrying with backoff.

    The API returns intermittent 404s on GetDataset under load -- rate limiting
    wearing a misleading status code. A first run at 16 workers without retries
    retrieved 3 frames out of 900 and reported "0 cameras"; the same requests
    serially with backoff succeed 12 out of 12. The failure was transient all
    along, and swallowing the exception hid that.
    """
    import time

    import kagglehub

    for attempt in range(tries):
        try:
            return Path(kagglehub.dataset_download(SLUG, path=remote))
        except Exception:
            if attempt == tries - 1:
                return None
            time.sleep(0.4 * (2**attempt))
    return None


def signature(path: Path) -> np.ndarray | None:
    """A blurred thumbnail. Vehicles wash out; the fixed background survives."""
    image = cv2.imread(str(path))
    if image is None:
        return None
    small = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    grey = cv2.GaussianBlur(grey, (5, 5), 0)
    return (grey - grey.mean()) / (grey.std() + 1e-6)


def group_by_camera(signatures: dict[str, np.ndarray], threshold: float = 0.80) -> dict[str, str]:
    """Greedy grouping by normalised correlation. Returns sequence -> camera id."""
    assignment: dict[str, str] = {}
    representatives: list[tuple[str, np.ndarray]] = []
    for sequence in sorted(signatures):
        vector = signatures[sequence]
        for camera, reference in representatives:
            score = float((vector * reference).mean())
            if score >= threshold:
                assignment[sequence] = camera
                break
        else:
            camera = f"detrac_cam{len(representatives) + 1:02d}"
            representatives.append((camera, vector))
            assignment[sequence] = camera
    return assignment


def build_clip(sequence: str, camera: str, frames: int, workers: int, fps: float = 25.0) -> bool:
    target = CLIPS / f"uadetrac_{sequence.lower()}.mp4"
    if target.exists():
        print(f"have    {target.relative_to(ROOT)}")
        return True
    names = [f"{PREFIX}/{sequence}/img{i:05d}.jpg" for i in range(1, frames + 1)]
    print(f"  pulling {len(names)} frames with {workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = list(pool.map(fetch_file, names))
    paths = [p for p in paths if p and p.exists()]
    if len(paths) < 50:
        print(f"skip    {sequence} (only {len(paths)} frames retrieved)")
        return False
    first = cv2.imread(str(paths[0]))
    if first is None:
        return False
    h, w = first.shape[:2]
    CLIPS.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for path in paths:
            frame = cv2.imread(str(path))
            if frame is not None:
                writer.write(frame)
    finally:
        writer.release()
    print(f"staged  {target.relative_to(ROOT)}  camera={camera}  {w}x{h}  {len(paths)} frames")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=int, default=6, help="Distinct cameras to stage.")
    parser.add_argument("--frames", type=int, default=900, help="Frames per staged clip.")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-pages", type=int, default=60)
    parser.add_argument(
        "--sequences", nargs="*", default=None,
        help="Explicit sequence ids, one per camera. Skips discovery and grouping.",
    )
    args = parser.parse_args()

    if args.sequences:
        staged = []
        for i, sequence in enumerate(args.sequences, 1):
            camera = f"detrac_cam{i:02d}"
            print(f"fetching {sequence} as {camera}", flush=True)
            if build_clip(sequence, camera, args.frames, args.workers):
                staged.append((camera, sequence))
        manifest = CLIPS / "manifest_uadetrac.csv"
        manifest.write_text(
            "camera_id,clip\n" + "".join(f"{c},uadetrac_{s.lower()}.mp4\n" for c, s in staged)
        )
        print(f"\n{len(staged)} clips from {len(staged)} cameras -> {manifest.relative_to(ROOT)}")
        return

    sequences = discover_sequences(max_pages=args.max_pages)
    print(f"discovered {len(sequences)} sequences: {', '.join(sequences[:10])}")
    if not sequences:
        raise SystemExit("no sequences found; check credentials")

    print("probing one frame per sequence to identify cameras by background", flush=True)
    probes = [f"{PREFIX}/{s}/img00001.jpg" for s in sequences]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(fetch_file, probes))

    signatures: dict[str, np.ndarray] = {}
    for sequence, path in zip(sequences, results, strict=True):
        if path is None:
            continue
        vector = signature(path)
        if vector is not None:
            signatures[sequence] = vector

    assignment = group_by_camera(signatures)
    cameras: dict[str, str] = {}
    for sequence, camera in sorted(assignment.items()):
        cameras.setdefault(camera, sequence)
    print(f"{len(signatures)} sequences -> {len(cameras)} distinct cameras")

    staged = []
    for camera, sequence in sorted(cameras.items())[: args.cameras]:
        print(f"fetching {sequence} as {camera}", flush=True)
        if build_clip(sequence, camera, args.frames, args.workers):
            staged.append((camera, sequence))

    manifest = CLIPS / "manifest_uadetrac.csv"
    manifest.write_text(
        "camera_id,clip\n" + "".join(f"{c},uadetrac_{s.lower()}.mp4\n" for c, s in staged)
    )
    print(f"\n{len(staged)} clips from {len(staged)} cameras -> {manifest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
