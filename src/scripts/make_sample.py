"""Build samples/kuration-drive-sample.zip: 15 real comma2k19 recordings, ready to upload.

    python src/scripts/make_sample.py                   # reads Chunk_1.zip over HTTP range requests
    python src/scripts/make_sample.py data/Chunk_1.zip  # or from a local copy

Same folder layout as comma's own zips, so the platform reads it like any chunk. To keep the file
small:
  * logs: comma's original files, but only the ones the pipeline reads (frame times, poses,
    steering, speed, gyro);
  * video: transcoded to 320x240 HEVC. The pipeline downsizes every frame to 160x120 anyway, so
    nothing it uses is lost. Each video is checked to keep exactly its original frame count.

comma2k19 is (c) comma.ai, MIT licence: https://github.com/commaai/comma2k19
"""
from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdrive.comma import PATHS  # noqa: E402
from kdrive.remote_zip import CHUNK_1_URL, open_zip  # noqa: E402

DONGLE = "b0c9d2329ad1606b"
# Daytime routes, three one-minute segments each, chosen for the most curves and lane changes.
SEGMENTS = {
    "2018-07-30--13-03-07": [15, 18, 22],
    "2018-08-02--08-34-47": [31, 34, 37],
    "2018-08-03--10-35-16": [7, 10, 13],
    "2018-08-06--10-04-53": [25, 30, 33],
    "2018-08-15--09-01-03": [16, 19, 22],
}
TOP = "kuration-drive-sample"
OUT = Path("samples/kuration-drive-sample.zip")


def frame_count(hevc: bytes) -> int:
    """Frames ffmpeg decodes from a raw HEVC stream (same flags as the pipeline's decoder)."""
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "hevc", "-r", "20", "-i", "pipe:0",
                          "-map", "0:v", "-f", "null", "-c:v", "rawvideo", "-", "-stats_period", "100",
                          "-progress", "pipe:1"], input=hevc, capture_output=True, check=True).stdout
    frames = [int(line.split("=")[1]) for line in out.decode().splitlines() if line.startswith("frame=")]
    return frames[-1] if frames else 0


def transcode(hevc: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp, "in.hevc"), Path(tmp, "out.hevc")
        src.write_bytes(hevc)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "hevc", "-r", "20", "-i", str(src),
                        "-vf", "scale=320:240:flags=area", "-c:v", "libx265", "-preset", "medium",
                        "-crf", "26", "-x265-params", "log-level=error", "-r", "20", "-f", "hevc",
                        str(dst)], check=True)
        return dst.read_bytes()


def fetch(args) -> dict:
    """All files for one segment, already shrunk: {relative path: bytes}."""
    zip_src, prefix = args
    zf = open_zip(zip_src)
    files = {}
    for rel in PATHS.values():
        files[rel] = zf.read(f"{prefix}/{rel}")
    original = zf.read(f"{prefix}/video.hevc")
    small = transcode(original)
    n0, n1 = frame_count(original), frame_count(small)
    if n0 != n1:
        raise SystemExit(f"{prefix}: transcode changed the frame count ({n0} -> {n1})")
    files["video.hevc"] = small
    print(f"  {prefix.split('/', 1)[1]}: {n1} frames, video {len(original) / 1e6:.1f} MB -> "
          f"{len(small) / 1e6:.2f} MB", flush=True)
    return files


README = """kuration-drive sample: 15 real driving recordings (comma2k19, Chunk 1)

Upload this zip on the platform's Sources page (Kind: "Upload a file").
5 daytime highway routes x 3 one-minute segments, with camera video, steering, speed and gyro.

Video is transcoded to 320x240 to keep the file small; logs are comma's original files.
Source: comma2k19 by comma.ai, MIT licence, https://github.com/commaai/comma2k19
"""


def main() -> None:
    zip_src = sys.argv[1] if len(sys.argv) > 1 else CHUNK_1_URL
    prefixes = [f"Chunk_1/{DONGLE}|{route}/{seg}" for route, segs in SEGMENTS.items() for seg in segs]
    print(f"building {OUT} from {len(prefixes)} segments of {zip_src}")
    with ProcessPoolExecutor(4) as ex:
        results = list(ex.map(fetch, [(zip_src, p) for p in prefixes]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w") as out:
        out.writestr(f"{TOP}/README.txt", README, compress_type=zipfile.ZIP_DEFLATED)
        for prefix, files in zip(prefixes, results):
            folder = f"{TOP}/{prefix.split('/', 1)[1]}"
            for rel, data in sorted(files.items()):
                kind = zipfile.ZIP_STORED if rel == "video.hevc" else zipfile.ZIP_DEFLATED
                out.writestr(f"{folder}/{rel}", data, compress_type=kind)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
