"""Encode IronAV CodecMem segments with a local Wan 2.1 video VAE.

Requires PyTorch and Diffusers. Pass the local Diffusers-format vae directory
with --checkpoint. See docs/sidecars.md for the input and latent wire format.
"""

import argparse
import base64
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKLWan


THUMBNAIL_SIDE = 32
WINDOW_FRAMES = 4
SPATIAL_STRIDE = 8
LATENT_CHANNELS = 16
# Keep both the sidecar's line limit and IronAV's per-string length limit.
PART_BYTES = 48 * 1024
BASE64_FRAGMENT_BYTES = 384


def send(message):
    print(json.dumps(message, allow_nan=False, separators=(",", ":")), flush=True)


def picture(frame):
    width, height = frame["width"], frame["height"]
    with Image.open(io.BytesIO(base64.b64decode(frame["png_base64"], validate=True))) as image:
        if image.format != "PNG" or image.size != (width, height):
            raise ValueError("CodecMem PNG dimensions disagree with the segment metadata")
        pixels = np.array(image.convert("RGB"), dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1).mul_(2 / 255).sub_(1)


def extend_edges(pixels, width, height):
    h, w = pixels.shape[-2:]
    if (w, h) == (width, height):
        return pixels
    if w > width or h > height:
        raise ValueError("CodecMem image is larger than the VAE input region")
    return torch.nn.functional.pad(pixels.unsqueeze(0), (0, width - w, 0, height - h), mode="replicate")[0]


def tubelet_clip(frames):
    if not 1 <= len(frames) <= WINDOW_FRAMES:
        raise ValueError("a CodecMem tubelet must have one to four frames")
    thumbnails = [extend_edges(picture(frame), THUMBNAIL_SIDE, THUMBNAIL_SIDE) for frame in frames]
    thumbnails.extend([thumbnails[-1]] * (WINDOW_FRAMES - len(thumbnails)))
    # Wan encodes the first frame separately and the next four together.
    return torch.stack([torch.zeros_like(thumbnails[0]), *thumbnails], dim=1)


class Encoder:
    def __init__(self, checkpoint, variant, device):
        self.device = torch.device(device)
        self.vae, loading = AutoencoderKLWan.from_pretrained(
            str(checkpoint),
            variant=variant,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float32,
            output_loading_info=True,
        )
        issues = {key: values for key, values in loading.items() if values}
        if issues:
            raise ValueError(f"the VAE checkpoint did not load cleanly: {list(issues)}")
        config = self.vae.config
        if (
            config.z_dim != LATENT_CHANNELS
            or config.get("scale_factor_spatial", SPATIAL_STRIDE) != SPATIAL_STRIDE
            or config.get("scale_factor_temporal", WINDOW_FRAMES) != WINDOW_FRAMES
            or len(config.latents_mean) != LATENT_CHANNELS
            or len(config.latents_std) != LATENT_CHANNELS
        ):
            raise ValueError("the checkpoint must be a Wan 2.1 VAE with 16 latent channels")
        self.vae.requires_grad_(False).eval().to(self.device)
        self.mean = torch.tensor(config.latents_mean, device=self.device).view(1, -1, 1, 1)
        self.std = torch.tensor(config.latents_std, device=self.device).view(1, -1, 1, 1)
        if not torch.isfinite(self.mean).all() or not (torch.isfinite(self.std) & (self.std > 0)).all():
            raise ValueError("invalid latent statistics in the VAE configuration")

    @torch.inference_mode()
    def encode(self, clips):
        videos = clips.to(self.device)
        modes = self.vae.encode(videos).latent_dist.mode()
        batch, _, frames, height, width = videos.shape
        expected = (batch, LATENT_CHANNELS, (frames - 1) // WINDOW_FRAMES + 1,
                    height // SPATIAL_STRIDE, width // SPATIAL_STRIDE)
        if modes.shape != expected:
            raise ValueError(f"VAE returned {list(modes.shape)} instead of {list(expected)}")
        # The last temporal slice represents the tubelet after the gray prefix.
        # For a single-frame anchor it is the only slice.
        latent = ((modes[:, :, -1] - self.mean) / self.std).to(torch.float16).cpu().contiguous()
        if not torch.isfinite(latent).all():
            raise ValueError("VAE latent is outside the finite float16 range")
        return latent


def report(latent, role, position, timestamps, device, request_id):
    data = latent.numpy().astype("<f2", copy=False).tobytes(order="C")
    for offset in range(0, len(data), PART_BYTES):
        part = data[offset:offset + PART_BYTES]
        fragments = [
            base64.b64encode(part[i:i + BASE64_FRAGMENT_BYTES]).decode("ascii")
            for i in range(0, len(part), BASE64_FRAGMENT_BYTES)
        ]
        observation = {
            "op": "observe",
            "kind": "codecmem_latent",
            "t": timestamps[0],
            "t_end": timestamps[-1],
            "data": {
                "encoder": "wan2.1-vae",
                "role": role,
                "position": position,
                "timestamps": timestamps,
                "device": device,
                "shape": list(latent.shape),
                "element_offset": offset // 2,
                "f16le_base64": fragments,
            },
        }
        if request_id is not None:
            observation["request_id"] = request_id
        send(observation)


def encode_segment(memory, encoder, batch_size, request_id):
    anchor = memory["anchor"]
    w, h = anchor["width"], anchor["height"]
    padded_w, padded_h = (
        (side + SPATIAL_STRIDE - 1) // SPATIAL_STRIDE * SPATIAL_STRIDE for side in (w, h)
    )
    anchor_clip = extend_edges(picture(anchor), padded_w, padded_h)[None, :, None]
    report(
        encoder.encode(anchor_clip)[0], "anchor",
        {"width": w, "height": h, "padded_width": padded_w, "padded_height": padded_h},
        [anchor["t"]], encoder.device.type, request_id,
    )

    tubelets = memory["tubelets"]
    for offset in range(0, len(tubelets), batch_size):
        group = tubelets[offset:offset + batch_size]
        clips = torch.stack([tubelet_clip(tubelet["frames"]) for tubelet in group])
        latents = encoder.encode(clips)
        for index, (tubelet, latent) in enumerate(zip(group, latents, strict=True), start=offset):
            position = {key: tubelet[key] for key in ("x", "y", "width", "height", "scale", "window_index")}
            position["tubelet_index"] = index
            timestamps = [frame["t"] for frame in tubelet["frames"]]
            report(latent, "tubelet", position, timestamps, encoder.device.type, request_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="local Diffusers-format Wan 2.1 vae directory")
    parser.add_argument("--variant", choices=("fp16",), help="load the fp16 safetensors variant")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, choices=range(1, 17), default=4, metavar="1..16")
    args = parser.parse_args()
    if not args.checkpoint.is_dir():
        parser.error("--checkpoint must be a local VAE directory")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested for the VAE but PyTorch cannot use it")
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    encoder = Encoder(args.checkpoint, args.variant, device)
    send({
        "op": "hello", "protocol": 1, "wants": {"codecmem": {}},
        "capabilities": {"codecmem_persistent": True},
    })

    for line in sys.stdin:
        message = json.loads(line)
        if message["op"] == "codecmem":
            if message.get("version") != 1:
                raise ValueError("this sidecar expects CodecMem input version 1")
            request_id = message.get("request_id")
            encode_segment(message["memory"], encoder, args.batch_size, request_id)
            if request_id is not None:
                send({"op": "codecmem_done", "request_id": request_id})
        elif message["op"] == "end":
            break


if __name__ == "__main__":
    main()
