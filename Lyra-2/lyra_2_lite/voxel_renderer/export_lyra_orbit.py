"""Export the mug orbit in Lyra-2's custom-trajectory format with first-hit depth."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import triton

from .render_spatial_window import _render, bake_window


def orbit_pose(phase):
    """World-to-camera transform for the mug video (right, down, forward)."""
    target = np.array([.49, .427, .50])
    azimuth = .22 + .47 * math.sin(phase)
    radius = .475 + .025 * (1 - math.cos(phase))
    eye = target + [radius * math.sin(azimuth), .196 + .045 * math.cos(phase), radius * math.cos(azimuth)]
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(right, forward) * -1, forward])
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = rotation
    w2c[:3, 3] = -rotation @ eye
    return w2c


def export(destination):
    width, height, grid = 832, 480, 1024
    spread = math.tan(math.radians(39) / 2)
    focal = height / (2 * spread)
    # The DDA samples pixel centers; Lyra indexes the first pixel at (0, 0).
    K = np.array([[focal, 0, (width-1)/2], [0, focal, (height-1)/2], [0, 0, 1]], np.float32)
    poses = np.stack([orbit_pose(2 * math.pi * i / 160) for i in range(161)])
    c2w = np.linalg.inv(poses[0])
    right, down, forward = c2w[:3, :3].T
    basis = np.stack([forward, right * spread, -down * spread])
    eye = c2w[:3, 3] * grid
    camera, axes = [torch.as_tensor(a, device="cuda", dtype=torch.float32) for a in (eye, basis)]
    window, _ = bake_window(grid)
    colors = torch.empty((height, width), dtype=torch.int32, device="cuda")
    depth = torch.empty_like(colors, dtype=torch.float32)
    _render[(triton.cdiv(colors.numel(), 32),)](
        window.slots.view(torch.int32), colors, width, height,
        grid // window.width, window.width, 0, 0, 0, camera, axes, BLOCK=32, num_warps=1,
        hit_depth=depth,
    )
    rgba = colors.cpu().numpy().view(np.uint8).reshape(height, width, 4)
    first_depth = depth.cpu().numpy()
    if not np.array_equal(first_depth > 0, rgba[..., 3] != 0):
        raise ValueError("First-frame depth disagrees with the renderer hit mask")
    destination.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba[..., :3]).save(destination / "first_frame.png")
    np.savez_compressed(
        destination / "trajectory.npz", w2c=poses, intrinsics=np.repeat(K[None], len(poses), axis=0),
        image_width=width, image_height=height, first_depth=first_depth,
    )
    caption = ("A close-up photograph of a red enamel coffee mug with a narrow cream stripe around "
               "its rim and a rounded handle on the right, on a wooden windowsill. Soft daylight "
               "reflects off the curved glaze and dark coffee. A teal window frame and distant hills "
               "remain in the background as the camera arcs gently around the stationary mug.")
    (destination / "captions.json").write_text(json.dumps({"0": caption, "81": caption}, indent=2) + "\n")
    print(f"{destination}: {len(poses)} camera poses, {np.count_nonzero(first_depth):,} first-frame hits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    export(parser.parse_args().destination)
