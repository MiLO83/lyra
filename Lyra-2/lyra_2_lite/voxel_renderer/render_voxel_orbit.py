# SPDX-License-Identifier: Apache-2.0
"""Render the reference voxel orbit. Pass the destination MP4 as the only argument."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import triton
from lyra_2_lite.voxel_renderer.render_spatial_window import SpatialWindow, paint_chunk, _render

width, height, fps, seconds = 1920, 1080, 30, 10
grid, side = 1024, 8
chunk = grid // side
target = np.array([.49, .427, .50])
window = SpatialWindow(width=side, chunk_size=chunk)
window.move((0, 0, 0))
for key in sorted(window.resident):
    block = paint_chunk(key, chunk, grid)
    if block[..., 3].any():
        window.put(key, torch.from_numpy(block))
print("Voxel scene ready", flush=True)
packed = window.slots.view(torch.int32)
output = torch.empty((height, width), device="cuda", dtype=torch.int32)
spread = math.tan(math.radians(39) / 2)
def frame(index):
    phase = 2 * math.pi * index / (fps * seconds)
    azimuth = .22 + .47 * math.sin(phase)
    radius = .475 + .025 * (1 - math.cos(phase))
    eye = target + [radius * math.sin(azimuth), .196 + .045 * math.cos(phase), radius * math.cos(azimuth)]
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    basis = np.stack([forward, right * spread, np.cross(right, forward) * spread])
    cam, axes = [torch.as_tensor(value, device="cuda", dtype=torch.float32) for value in (eye * grid, basis)]
    _render[(triton.cdiv(output.numel(), 32),)](
        packed, output, width, height, chunk, side, 0, 0, 0, cam, axes, BLOCK=32, num_warps=1
    )
    return output.cpu().numpy()

destination = Path(sys.argv[1])
temp = destination.with_suffix(".partial.mp4")
command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pixel_format", "rgba", "-video_size", f"{width}x{height}", "-framerate", str(fps),
           "-i", "pipe:0", "-an", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
           "-c:v", "libx264", "-threads", "6", "-crf", "16", "-preset", "fast",
           "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-movflags", "+faststart", str(temp)]
try:
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for index in range(fps * seconds):
            pixels = frame(index)
            if index == 0:
                first = pixels.copy()
            proc.stdin.write(memoryview(pixels).cast("B"))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Encoding failed")
    assert np.array_equal(first, frame(fps * seconds)), "Loop closure differs"
    temp.replace(destination)
finally:
    temp.unlink(missing_ok=True)
print("Rendered 300 frames; loop closure matches pixel for pixel.", flush=True)
