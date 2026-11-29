# SPDX-License-Identifier: Apache-2.0
"""Build a persistent two-layer Gaussian scene from one RGB image."""
import argparse
import math
from pathlib import Path
import subprocess

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from scipy import ndimage
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, SamModel, SamProcessor


DEPTH = dict(pretrained_model_name_or_path="depth-anything/Depth-Anything-V2-Small-hf",
             revision="5426e4f0f36572d16453bbda7a8389317b1bef99")
SAM = dict(pretrained_model_name_or_path="facebook/sam-vit-base",
           revision="70c1a07f894ebb5b307fd9eaaee97b9dfc16068f")


@torch.inference_mode()
def segment(image, point, device):
    processor = SamProcessor.from_pretrained(**SAM)
    model = SamModel.from_pretrained(**SAM).eval().to(device)
    x, y = point
    batch = processor(images=image, input_points=[[[x * (image.width - 1), y * (image.height - 1)]]],
                      return_tensors="pt").to(device)
    result = model(**batch)
    masks = processor.post_process_masks(result.pred_masks.cpu(), batch.original_sizes.cpu(),
                                         batch.reshaped_input_sizes.cpu())[0][0]
    mask = masks[int(result.iou_scores.flatten().argmax())].numpy()
    if mask.all() or not mask.any():
        raise ValueError("Select a point inside a distinct foreground object with --point X Y")
    return mask


def complete_background(image, mask):
    weights = hf_hub_download("Carve/LaMa-ONNX", "lama_fp32.onnx",
                              revision="c3c0c9e468934d62e79c329e35d82dd09ff8c444")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(weights, opts, providers=["CPUExecutionProvider"])
    size = (512, 512)
    rgb = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.LANCZOS), np.float32)
    holes = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST), np.float32)
    result, = session.run(None, {"image": rgb.transpose(2, 0, 1)[None] / 255,
                                 "mask": holes[None, None]})
    filled = np.clip(result[0].transpose(1, 2, 0), 0, 255).astype(np.uint8)
    complete = image.copy()
    complete[mask] = np.asarray(Image.fromarray(filled).resize(
        (image.shape[1], image.shape[0]), Image.Resampling.BICUBIC))[mask]
    return complete


@torch.inference_mode()
def estimate_disparities(images, device):
    processor = AutoImageProcessor.from_pretrained(**DEPTH)
    model = AutoModelForDepthEstimation.from_pretrained(**DEPTH).eval().to(device)
    disparities = []
    for image in images:
        batch = processor(images=image, return_tensors="pt").to(device)
        prediction = model(**batch).predicted_depth
        disparity = torch.nn.functional.interpolate(prediction[:, None], image.shape[:2],
                                                     mode="bilinear", align_corners=False)
        disparities.append(disparity[0, 0].cpu().numpy())
    return disparities


def layer(rgb, depth, keep, offset, principal, focal, stride):
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    sampled = keep[v, u]
    v, u = v[sampled], u[sampled]
    z = depth[v, u]
    rows = np.zeros((len(z), 26), dtype="<f4")
    rows[:, 0] = (u - offset[0] - principal[0]) * z / focal
    rows[:, 1] = -(v - offset[1] - principal[1]) * z / focal
    rows[:, 2] = -z
    rows[:, 5] = 1
    rows[:, 6:9] = (rgb[v, u] / 255.0 - .5) / .28209479177387814
    rows[:, 18] = math.log(.98 / .02)
    sigma = stride * .73 * z / focal
    rows[:, 19:22] = np.log(sigma[:, None] * np.array([1, 1, .25]))
    rows[:, 22] = 1
    return rows


def write_world(path, layers):
    fields = ["x", "y", "z", "nx", "ny", "nz"]
    for prefix, count in [("f_dc", 3), ("f_rest", 9), ("opacity", 1), ("scale", 3), ("rot", 4)]:
        fields.extend([prefix] if count == 1 else [f"{prefix}_{i}" for i in range(count)])
    count = sum(map(len, layers))
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    header.extend(f"property float {field}" for field in fields)
    with path.open("wb") as out:
        out.write(("\n".join(header) + "\nend_header\n").encode("ascii"))
        for rows in layers:
            rows.tofile(out)
    return count


def camera_track(focus, frames):
    poses = []
    pivot = np.array([0, 0, -focus])
    for phase in np.linspace(0, 2 * np.pi, frames, endpoint=False):
        angle = .11 * np.sin(phase)
        back = np.array([np.sin(angle), .014 * np.sin(2 * phase), np.cos(angle)])
        back /= np.linalg.norm(back)
        right = np.cross([0, 1, 0], back)
        right /= np.linalg.norm(right)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((right, np.cross(back, right), back))
        pose[:3, 3] = pivot + focus * back
        poses.append(pose)
    return np.asarray(poses, dtype=np.float32)


def preview(path, size, reference, fps):
    from bench_mug_splats_cuda import MugRenderer

    w, h = size
    renderer = MugRenderer(path, w, h)
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-vcodec", "libx264", "-crf", "17",
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-movflags",
               "+faststart", str(path.with_suffix(".mp4"))]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index, pose in enumerate(renderer.poses):
            frame = renderer.render(pose).cpu().numpy()
            if index == 0:
                first = frame.copy()
            if index == len(renderer.poses) // 4:
                Image.fromarray(frame).save(path.with_name("side-view.jpg"), quality=95)
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed to encode preview")
    revisit = renderer.render(renderer.poses[0]).cpu().numpy()
    error = np.abs(first.astype(float) - revisit)
    mse = np.mean((reference.astype(float) - first) ** 2)
    print(f"Source-view PSNR {10 * np.log10(255 ** 2 / max(mse, 1e-12)):.2f} dB. "
          f"Maximum revisit difference {error.max():.0f}/255.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="Output directory")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--point", type=float, nargs=2, default=(.5, .5),
                        help="Foreground point, normalized from the top left")
    parser.add_argument("--preview", action="store_true", help="Render the camera track with CUDA")
    args = parser.parse_args()
    if args.width < 32 or args.stride < 1 or not all(0 <= n <= 1 for n in args.point):
        parser.error("Width must be at least 32, stride positive, and point coordinates in [0,1]")
    with Image.open(args.image) as source:
        source = ImageOps.exif_transpose(source).convert("RGB")
        w = args.width
        h = max(1, round(source.height * w / source.width))
        image = source.resize((w, h), Image.Resampling.LANCZOS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mask = segment(image, args.point, device)
    rgb = np.array(image)
    px, py = max(2, round(w * .09)), max(2, round(h * .09))
    center = np.s_[py:py + h, px:px + w]
    padded = np.pad(rgb, ((py, py), (px, px), (0, 0)), mode="edge")
    hole = np.ones(padded.shape[:2], bool)
    hole[center] = ndimage.binary_dilation(mask, iterations=max(2, round(w * .009)))
    completed = complete_background(padded, hole)
    disp, back_disp = estimate_disparities([rgb, completed], device)
    # Match independent relative depth predictions where both images show the same background.
    known = ~hole[center]
    if known.sum() < 16:
        raise ValueError("Too little visible background for depth alignment. Try another foreground point.")
    low, high = np.percentile(disp, [1, 99])
    x, y = back_disp[center][known], disp[known]
    x_span = np.diff(np.percentile(x, [10, 90])).item()
    y_span = np.diff(np.percentile(y, [10, 90])).item()
    slope = y_span / x_span if x_span > 1e-5 else 1.
    aligned = back_disp * slope + np.median(y - x * slope)

    def depth(disparity):
        normalized = np.clip((disparity - low) / max(high - low, 1e-5), 0, 1)
        return 1 / (.36 + .95 * normalized)

    front_z, back_z = depth(disp), depth(aligned)
    back_z[center][mask] = np.maximum(back_z[center][mask], front_z[mask] * 1.06)
    # Preserve every visible background pixel, including the inpainting mask's dilation band.
    background = completed.copy()
    background[center][~mask] = rgb[~mask]
    back_z[center][~mask] = front_z[~mask]
    fov = math.radians(58)
    focal = w / (2 * math.tan(fov / 2))
    principal = ((w - 1) / 2, (h - 1) / 2)
    foreground = layer(rgb, front_z, mask, (0, 0), principal, focal, args.stride)
    backing = layer(background, back_z, np.ones_like(hole), (px, py), principal, focal, args.stride)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "world.ply"
    count = write_world(path, [foreground, backing])
    fps = 24
    poses = camera_track(np.median(front_z[mask]), 5 * fps)
    np.savez(path.with_suffix(".npz"), camera_to_world=poses, horizontal_fov=fov, fps=fps)
    Image.fromarray(background).save(args.output / "background.jpg", quality=93)
    Image.fromarray(mask).save(args.output / "foreground.png")
    print(f"{count:,} Gaussians, {mask.mean():.1%} foreground coverage, {path}", flush=True)
    if args.preview:
        preview(path, (w, h), rgb, fps)


if __name__ == "__main__":
    main()
