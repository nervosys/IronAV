"""Compare sequential CPU or NVIDIA GPU video decoding to TorchCodec 1.0.0.

Build IronAV with `cargo build --release --locked -p ironav-player --no-default-features
--example bench_torchcodec`. In a Python 3.11+ environment with `torchcodec==1.0.0`,
`torch>=2.11`, and shared FFmpeg libraries, run:

    python bench/vs_torchcodec.py --ironav PATH_TO_WORKER clip.mp4 another.mp4

Use single-video-stream H.264 or HEVC SDR clips (AV1 too with `--device cuda`).
Both workers open, demux, decode,
drain, and materialize RGB8 frames in host memory. CPU runs use the same decoder
thread budget. With CUDA-enabled PyTorch and TorchCodec and compatible NVIDIA
drivers and FFmpeg, use `--device cuda`. Both decoders must use CUDA device 0.
CUDA trials start both workers in fresh processes and time initialization of
their GPU contexts as well as each library's transfer to host memory.
Process startup, Python imports, and output verification are outside the timed region.
The verification pass also warms the file cache. Trials alternate execution order.
Timestamps are compared relative to the first frame. The report records any
timeline offset. `--min-speedup 1.01` makes every case require a 1% throughput lead.

Use `--output planar` to measure CPU decode into tightly packed native YUV
planes. This mode uses NumPy to verify a checksum for each plane of every
frame and skips RGB conversion. RGB remains the default for CPU and CUDA.
"""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import zlib

import torch
import torchcodec
from torchcodec.decoders import ColorConverter, Demuxer, VideoPacketDecoder


def ironav_decode(binary, path, threads, verify=False, *, device="cpu", output="rgb"):
    mode = "verify" if verify else "time"
    if output == "planar":
        mode += "-planar"
    args = [binary, path, str(threads), mode]
    if device == "cuda":
        args.append(device)
    result = json.loads(subprocess.check_output(args, text=True))
    if result.get("device", "cpu") != device:
        raise ValueError(f"IronAV reported {result.get('device')} for a {device} run")
    if result.get("output", "rgb") != output:
        raise ValueError(f"IronAV did not produce {output} output")
    return result


def torchcodec_decode(path, threads, verify=False, *, device="cpu", output="rgb"):
    target = torch.device("cuda:0" if device == "cuda" else "cpu")
    start = time.perf_counter()
    demuxer = Demuxer(path, streams="video")
    stream, = demuxer.streams
    decoder = VideoPacketDecoder(stream.codec_parameters, device=target, num_ffmpeg_threads=threads)
    converter = ColorConverter(device=target) if output == "rgb" else None

    def decoded_frames():
        for packet in demuxer:
            yield from decoder.decode(packet)
        yield from decoder.drain()

    first = None
    size = None
    count = 0
    timestamps = []
    pixels = []
    planar_frames = []
    for decoded in decoded_frames():
        if device == "cuda" and (decoded.storage_cuda is None or decoded.storage_cuda.device != target):
            raise ValueError("TorchCodec's CUDA decoder returned a frame outside the requested GPU")
        if converter is None:
            planes = tuple(plane.contiguous() for plane in decoded.planes)
            if first is None:
                first = time.perf_counter() - start
                height, width = planes[0].shape
                size = [width, height]
            count += 1
            if verify:
                timestamps.append(decoded.pts_seconds)
                height, width = planes[0].shape
                pixel_format = decoded.pixel_format
                # FFmpeg's legacy full-range names have the same plane layout.
                if pixel_format.startswith("yuvj"):
                    pixel_format = "yuv" + pixel_format[4:]
                planar_frames.append({
                    "size": [width, height],
                    "format": pixel_format,
                    "crc32": [zlib.crc32(plane.numpy()) for plane in planes],
                })
            continue
        rgb = converter.convert(decoded).data
        if device == "cuda":
            if rgb.device != target:
                raise ValueError(f"TorchCodec converted on {rgb.device}, expected {target}")
            rgb = rgb.cpu()
        if first is None:
            first = time.perf_counter() - start
            channels, height, width = rgb.shape
            if channels != 3 or rgb.dtype != torch.uint8:
                raise ValueError("expected three-channel uint8 output")
            size = [width, height]
        count += 1
        if verify:
            _, height, width = rgb.shape
            timestamps.append(decoded.pts_seconds)
            for n in range(1, 4):
                pixels.extend(rgb[:, n * height // 4, n * width // 4].tolist())
    elapsed = time.perf_counter() - start
    if not count:
        raise ValueError(f"TorchCodec decoded no frames from {path}")
    return {
        "frames": count,
        "size": size,
        "first_frame_s": first,
        "elapsed_s": elapsed,
        "pts_seconds": timestamps,
        "rgb_samples": pixels,
        "output": output,
        "planar_frames": planar_frames,
    }


def verify_results(ironav, torchcodec, max_rgb_mae):
    for field in ("size", "frames"):
        if ironav[field] != torchcodec[field]:
            raise ValueError(f"{field} mismatch: {ironav[field]} vs {torchcodec[field]}")
    points = ironav["pts_seconds"], torchcodec["pts_seconds"]
    origin_offset = points[0][0] - points[1][0]
    timestamp_error = max(abs(a - b - origin_offset) for a, b in zip(*points, strict=True))
    if timestamp_error > 1e-6:
        raise ValueError(f"frame presentation timestamps differ by up to {timestamp_error:.6f} s")
    output = ironav.get("output", "rgb")
    if output != torchcodec.get("output", "rgb"):
        raise ValueError("workers reported different output modes")
    if output == "planar":
        actual_frames, expected_frames = ironav["planar_frames"], torchcodec["planar_frames"]
        if len(actual_frames) != ironav["frames"] or len(expected_frames) != torchcodec["frames"]:
            raise ValueError("missing planar verification data")
        for i, (actual, expected) in enumerate(zip(actual_frames, expected_frames, strict=True)):
            if actual != expected:
                raise ValueError(f"decoded planar output differs at frame {i}: {actual} vs {expected}")
        return None, origin_offset
    mae = statistics.mean(abs(a - b) for a, b in zip(
        ironav["rgb_samples"], torchcodec["rgb_samples"], strict=True,
    ))
    if mae > max_rgb_mae:
        raise ValueError(f"sampled RGB mean absolute error {mae:.3f} exceeds {max_rgb_mae:.3f}")
    return mae, origin_offset


def measure(binary, path, threads, repeats, max_rgb_mae, device, output="rgb"):
    def reference(verify=False):
        if device == "cpu":
            return torchcodec_decode(path, threads, verify=verify, output=output)
        args = [sys.executable, "-B", str(Path(__file__).resolve()), "--cuda-reference-worker", path,
                "verify" if verify else "time"]
        return json.loads(subprocess.check_output(args, text=True))

    verified_ironav = ironav_decode(binary, path, threads, verify=True, device=device, output=output)
    verified_torchcodec = reference(verify=True)
    mae, origin_offset = verify_results(verified_ironav, verified_torchcodec, max_rgb_mae)
    workers = (lambda: ironav_decode(binary, path, threads, device=device, output=output), reference)
    trials = ([], [])
    for repeat in range(repeats):
        for index in ((0, 1) if repeat % 2 == 0 else (1, 0)):
            result = workers[index]()
            if result["frames"] != verified_ironav["frames"] or result["size"] != verified_ironav["size"]:
                raise ValueError(f"timed run disagreed with verification for {path}")
            trials[index].append(result)

    def median(worker, field):
        return statistics.median(result[field] for result in trials[worker])

    frames = verified_ironav["frames"]
    return {
        "clip": str(path),
        "threads": threads if device == "cpu" else None,
        "device": device,
        "output": output,
        "frames": frames,
        "size": verified_ironav["size"],
        "ironav_fps": frames / median(0, "elapsed_s"),
        "torchcodec_fps": frames / median(1, "elapsed_s"),
        "speedup": median(1, "elapsed_s") / median(0, "elapsed_s"),
        "ironav_first_ms": 1000 * median(0, "first_frame_s"),
        "torchcodec_first_ms": 1000 * median(1, "first_frame_s"),
        "sampled_rgb_mae": mae,
        "ironav_pts_offset_s": origin_offset,
    }


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--ironav", required=True, type=Path, help="path to release-mode bench_torchcodec")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", choices=["rgb", "planar"], default="rgb")
    parser.add_argument("--threads", nargs="+", type=positive_int, help="CPU decoder threads, defaults to 1 and 4")
    parser.add_argument("--repeats", type=positive_int, default=5)
    parser.add_argument("--max-rgb-mae", type=float, default=3.0)
    parser.add_argument("--min-speedup", type=float)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if torchcodec.__version__.split("+", 1)[0] != "1.0.0":
        parser.error(f"expected TorchCodec 1.0.0, found {torchcodec.__version__}")
    if args.device == "cuda":
        if args.output == "planar":
            parser.error("--output planar requires --device cpu")
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in the current PyTorch environment")
        if args.threads is not None:
            parser.error("--threads applies to CPU decoding")
    thread_counts = (args.threads or [1, 4]) if args.device == "cpu" else [1]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    rows = []
    print(f"TorchCodec {torchcodec.__version__}, torch {torch.__version__}, {args.device.upper()}, median of {args.repeats}", flush=True)
    first_label, check_label = ("first RGB ms", "RGB MAE") if args.output == "rgb" else ("first frame ms", "Plane checksums")
    print(f"| Clip | CPU decode threads | Frames | IronAV fps | TorchCodec fps | Speedup | IronAV / TorchCodec {first_label} | {check_label} |", flush=True)
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for clip in args.clips:
        for threads in thread_counts:
            row = measure(args.ironav.resolve(), clip.resolve(), threads, args.repeats, args.max_rgb_mae, args.device, args.output)
            rows.append(row)
            check = f"{row['sampled_rgb_mae']:.3f}" if args.output == "rgb" else "match"
            print(
                f"| {clip.name} | {row['threads'] or '-'} | {row['frames']} | {row['ironav_fps']:.1f} | "
                f"{row['torchcodec_fps']:.1f} | {row['speedup']:.2f}x | "
                f"{row['ironav_first_ms']:.2f} / {row['torchcodec_first_ms']:.2f} | {check} |",
                flush=True,
            )
    if args.json_out:
        args.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return int(args.min_speedup is not None and any(row["speedup"] < args.min_speedup for row in rows))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cuda-reference-worker"]:
        _, _, path, mode = sys.argv
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        print(json.dumps(torchcodec_decode(Path(path), 1, verify=mode == "verify", device="cuda")))
    else:
        raise SystemExit(main())
