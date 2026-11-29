"""Render a stored RGBA voxel window with one first-hit DDA ray per output pixel."""

import argparse
import math
import statistics
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import triton
import triton.language as tl

from ..scripts.check_spatial_window import SpatialWindow


@triton.jit
def _render(slots, image, width: tl.constexpr, height: tl.constexpr,
            chunk: tl.constexpr, side: tl.constexpr, origin_x, origin_y, origin_z,
            camera, basis, BLOCK: tl.constexpr, hit_depth=None):
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = pixel < width * height
    # Sample the center of each pixel. The camera basis includes the field of view.
    u = (2.0 * (pixel % width + 0.5) - width) / height
    v = 1.0 - 2.0 * (pixel // width + 0.5) / height
    dx = tl.load(basis) + u * tl.load(basis + 3) + v * tl.load(basis + 6)
    dy = tl.load(basis + 1) + u * tl.load(basis + 4) + v * tl.load(basis + 7)
    dz = tl.load(basis + 2) + u * tl.load(basis + 5) + v * tl.load(basis + 8)
    # Camera is in global voxel units; traversal below is local to the resident box.
    ox = tl.load(camera) - origin_x * chunk
    oy = tl.load(camera + 1) - origin_y * chunk
    oz = tl.load(camera + 2) - origin_z * chunk
    size: tl.constexpr = chunk * side
    near_x, far_x = _slab(ox, dx, size)
    near_y, far_y = _slab(oy, dy, size)
    near_z, far_z = _slab(oz, dz, size)
    enter = tl.maximum(0., tl.maximum(near_x, tl.maximum(near_y, near_z)))
    leave = tl.minimum(far_x, tl.minimum(far_y, far_z))
    x, sx, tx, delta_x = _axis(ox, dx, enter, size)
    y, sy, ty, delta_y = _axis(oy, dy, enter, size)
    z, sz, tz, delta_z = _axis(oz, dz, enter, size)
    active = valid & (enter < leave)
    # Blue sky on misses. Alpha marks voxels hit, for validation.
    r = tl.full((BLOCK,), 175, tl.int32)
    g = tl.full((BLOCK,), 206, tl.int32)
    b = tl.full((BLOCK,), 211, tl.int32)
    hit_any = tl.full((BLOCK,), False, tl.int1)
    if hit_depth is not None:
        cell_entry = enter
        depth = tl.full((BLOCK,), 0., tl.float32)
    while tl.sum(active.to(tl.int32), 0) > 0:
        # Ring slots and voxel bytes use the same layout as SpatialWindow._slot.
        cx = (x // chunk + origin_x) & (side - 1)
        cy = (y // chunk + origin_y) & (side - 1)
        cz = (z // chunk + origin_z) & (side - 1)
        slot = (cx * side + cy) * side + cz
        local = ((x % chunk) * chunk + y % chunk) * chunk + z % chunk
        addr = slot.to(tl.int64) * (chunk * chunk * chunk) + local
        rgba = tl.load(slots + addr, mask=active, other=0).to(tl.uint32)
        hit = active & ((rgba >> 24) != 0)
        hit_any |= hit
        r = tl.where(hit, (rgba & 255).to(tl.int32), r)
        g = tl.where(hit, ((rgba >> 8) & 255).to(tl.int32), g)
        b = tl.where(hit, ((rgba >> 16) & 255).to(tl.int32), b)
        t = tl.minimum(tx, tl.minimum(ty, tz))
        if hit_depth is not None:
            # The camera-forward component of the unnormalized ray is one.
            # Express optical-axis depth in the orbit's unit-cube coordinates.
            depth = tl.where(hit, cell_entry / size, depth)
            cell_entry = t
        # Step both axes at edges, all three at corners.
        mx, my, mz = tx <= t, ty <= t, tz <= t
        x += tl.where(mx, sx, 0)
        y += tl.where(my, sy, 0)
        z += tl.where(mz, sz, 0)
        tx += tl.where(mx, delta_x, 0.)
        ty += tl.where(my, delta_y, 0.)
        tz += tl.where(mz, delta_z, 0.)
        active &= (~hit) & (t < leave) & (x >= 0) & (x < size) & (y >= 0) & (y < size) & (z >= 0) & (z < size)
    packed = r | (g << 8) | (b << 16) | (hit_any.to(tl.int32) << 24)
    tl.store(image + pixel, packed, mask=valid)
    if hit_depth is not None:
        tl.store(hit_depth + pixel, depth, mask=valid)


@triton.jit
def _slab(o, d, size: tl.constexpr):
    a = -o / d
    b = (size - o) / d
    inside = (o >= 0) & (o < size)
    return (tl.where(d == 0, tl.where(inside, -float("inf"), float("inf")), tl.minimum(a, b)),
            tl.where(d == 0, tl.where(inside, float("inf"), -float("inf")), tl.maximum(a, b)))


@triton.jit
def _axis(o, d, enter, size: tl.constexpr):
    p = o + enter * d
    # On an exact plane a negative ray starts in the lower cell.
    cell = tl.where(d < 0, tl.ceil(p) - 1, tl.floor(p)).to(tl.int32)
    cell = tl.maximum(0, tl.minimum(size - 1, cell))
    step = tl.where(d < 0, -1, 1)
    edge = cell + (d > 0).to(tl.int32)
    crossing = tl.where(d == 0, float("inf"), (edge - o) / d)
    return cell, step, crossing, tl.abs(1. / d)


def paint_chunk(key, chunk, size):
    """Bake a red enamel mug, wooden sill and window into actual RGBA cells."""
    axes = [(k * chunk + np.arange(chunk, dtype=np.float32) + .5) / size for k in key]
    x, y, z = np.ix_(*axes)
    rgba = np.zeros((chunk, chunk, chunk, 4), dtype=np.uint8)

    def paint(mask, color, light=1.):
        mask = np.broadcast_to(mask, rgba.shape[:3])
        if mask.any():
            shades = np.broadcast_to(light, mask.shape)[mask]
            rgba[mask, :3] = np.clip(shades[:, None] * color, 0, 255)
            rgba[mask, 3] = 255

    # Two ridgelines outside the window.
    ridge = .48 + .05 * np.sin(9 * x) + .025 * np.sin(26 * x)
    paint((z < .015) & (y < ridge), (126, 165, 169))
    paint((z < .015) & (y < .39 + .04 * np.sin(13 * x)), (91, 141, 144))
    frame = (abs(x - .21) < .013) | (abs(x - .8) < .013) | (abs(y - .68) < .012) | (y < .335)
    paint(frame & (abs(z - .18) < .022), (56, 101, 102), .9 + .1 * np.sin(45 * z))
    radius = np.sqrt((x - .45)**2 + (z - .50)**2)
    grain = .96 + .04 * np.sin(410 * z + 4 * np.sin(12 * x)) + .02 * np.sin(900 * z)
    shadow = 1 - .34 * np.exp(-((x - .48) / .15)**2 - ((z - .50) / .13)**2)
    paint((y > .28) & (y < .31) & (z > .13) & (z < .79), (215, 167, 113), grain * shadow)
    h = (y - .31) / .235
    outer = .095 + .019 * np.clip(h, 0, 1)
    wall = (h >= 0) & (h < 1) & (radius <= outer) & ((radius >= outer - .009) | (h < .045))
    angle = np.arctan2(z - .5, x - .45)
    glaze = .77 + .23 * np.cos(angle - 2.2) + .15 * np.exp(-((angle - 1.8) / .12)**2)
    handle = np.sqrt(((x - .562) / .073)**2 + ((y - .428) / .078)**2)
    paint((handle - 1)**2 + ((z - .50) / .074)**2 < .18**2,
          (195, 52, 47), .89 + .1 * np.sin(36 * y))
    paint(wall, (204, 51, 45), glaze)
    paint(wall & (h > .91) & (h < .952), (250, 213, 163), glaze)
    rim = (radius - .110)**2 + (y - .545)**2 < .006**2
    paint(rim, (250, 219, 182), .9 + .1 * np.cos(angle - 2.2))
    coffee = (abs(y - .524) < .003) & (radius < .105)
    paint(coffee, (74, 42, 31), 1 + .6 * np.exp(-((radius - .10) / .003)**2))
    return rgba


def camera_tensors(size):
    eye = np.array([.62, .62, .92])
    direction = np.array([.48, .432, .5]) - eye
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, [0, 1, 0])
    right /= np.linalg.norm(right)
    spread = math.tan(math.radians(39) / 2)
    basis = np.stack((direction, right * spread, np.cross(right, direction) * spread))
    return tuple(torch.tensor(a, dtype=torch.float32, device="cuda") for a in (eye * size, basis))


def bake_window(grid):
    side = 8
    chunk = grid // side
    window = SpatialWindow(width=side, chunk_size=chunk)
    window.move((0, 0, 0))
    occupied = 0
    for key in sorted(window.resident):
        voxels = paint_chunk(key, chunk, grid)
        count = np.count_nonzero(voxels[..., 3])
        if count:
            window.put(key, torch.from_numpy(voxels))
            occupied += count
    return window, occupied


def run(args):
    window, occupied = bake_window(args.grid)
    side = window.width
    chunk = args.grid // side
    home = (0, 0, 0)
    camera, basis = camera_tensors(args.grid)
    output = torch.empty((args.height, args.width), device="cuda", dtype=torch.int32)
    # One packed load reads the RGBA bytes for one cell.
    packed = window.slots.view(torch.int32)
    def render(origin):
        _render[(triton.cdiv(output.numel(), 32),)](
            packed, output, args.width, args.height, chunk, side, *origin,
            camera, basis, BLOCK=32, num_warps=1,
        )

    render(home)
    original = output.clone()
    hits = torch.count_nonzero(original >> 24).item()
    assert 0 < hits < original.numel(), "expected both voxel hits and sky"
    away = (side, 0, 0)
    window.move(away)
    render(away)
    assert torch.count_nonzero(output >> 24).item() == 0, "evicted scene still visible"
    window.move(home)
    render(home)
    assert torch.equal(original, output), "render changed after eviction and reload"

    timings = []
    for _ in range(7):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        render(home)
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end))
    rgb = output.cpu().numpy().view(np.uint8).reshape(args.height, args.width, 4)[..., :3]
    Image.fromarray(rgb).save(args.output)
    print(f"{torch.cuda.get_device_name()} | {args.grid}^3 cells | {occupied:,} occupied")
    print(f"{window.slots.nbytes / 2**20:g} MiB voxel payload | {output.numel():,} rays | {hits:,} hits")
    print(f"Median GPU render {statistics.median(timings):.2f} ms (7 warm frames)")
    print(f"Eviction and reload: pixel-exact | {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=(128, 256, 512, 1024), type=int, default=512)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--output", type=Path, default=Path("window-mug.png"))
    args = parser.parse_args()
    if min(args.width, args.height) < 1:
        parser.error("image dimensions must be positive")
    run(args)
