# SPDX-License-Identifier: Apache-2.0
"""Benchmark the mug's CUDA splat renderer. Run beside render_mug_splats.py."""
import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
import triton
import triton.language as tl

from render_mug_splats import load_splats


@triton.jit
def _project(points, camera, projected, bounds, counts, N: tl.constexpr, W: tl.constexpr,
             H: tl.constexpr, F: tl.constexpr, TILE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    dx = tl.load(points + i, valid, 0) - tl.load(camera + 3)
    dy = tl.load(points + N + i, valid, 0) - tl.load(camera + 7)
    dz = tl.load(points + 2*N + i, valid, 0) - tl.load(camera + 11)
    # Columns of a Blender camera pose are right, up and backward.
    rx, ry, rz = tl.load(camera), tl.load(camera+4), tl.load(camera+8)
    ux, uy, uz = -tl.load(camera+1), -tl.load(camera+5), -tl.load(camera+9)
    fx, fy, fz = -tl.load(camera+2), -tl.load(camera+6), -tl.load(camera+10)
    z = dx*fx + dy*fy + dz*fz
    safe_z = tl.maximum(z, .01)
    u = (dx*rx + dy*ry + dz*rz)/safe_z
    v = (dx*ux + dy*uy + dz*uz)/safe_z
    x, y = F*u + (W-1)/2, F*v + (H-1)/2

    nx = tl.load(points+3*N+i, valid, 0)
    ny = tl.load(points+4*N+i, valid, 0)
    nz = tl.load(points+5*N+i, valid, 0)
    nf = nx*fx + ny*fy + nz*fz
    jn_x = nx*rx + ny*ry + nz*rz - u*nf
    jn_y = nx*ux + ny*uy + nz*uz - v*nf
    variance = tl.load(points+18*N+i,valid,0)
    extra = tl.load(points+19*N+i,valid,0)
    sq = (F/safe_z)*(F/safe_z)
    a = sq*(variance*(1+u*u)+extra*jn_x*jn_x)+.25
    b = sq*(variance*u*v+extra*jn_x*jn_y)
    c = sq*(variance*(1+v*v)+extra*jn_y*jn_y)+.25
    det = a*c-b*b
    tl.store(projected+i,x,valid)
    tl.store(projected+N+i,y,valid)
    tl.store(projected+2*N+i,c/det,valid)
    tl.store(projected+3*N+i,-2*b/det,valid)
    tl.store(projected+4*N+i,a/det,valid)
    sh = .4886025119029199 * tl.rsqrt(tl.maximum(dx*dx+dy*dy+dz*dz,1.e-12))
    for k in tl.static_range(3):
        base = tl.load(points+(6+k)*N+i,valid,0)
        p = points + (9+k*3)*N+i
        color = base + sh*(-dy*tl.load(p,valid,0)+dz*tl.load(p+N,valid,0)-dx*tl.load(p+2*N,valid,0))
        tl.store(projected+(5+k)*N+i,tl.minimum(1.,tl.maximum(0.,color)),valid)
    tl.store(projected+8*N+i,tl.load(points+20*N+i,valid,0),valid)
    tl.store(projected+9*N+i,z,valid)
    # Inclusive pixel bounds of the three-sigma footprint, clipped before binning.
    ex, ey = 3*tl.sqrt(a), 3*tl.sqrt(c)
    x0 = tl.maximum(0.,tl.ceil(x-ex)).to(tl.int32)
    y0 = tl.maximum(0.,tl.ceil(y-ey)).to(tl.int32)
    x1 = tl.minimum(W-1.,tl.floor(x+ex)).to(tl.int32)
    y1 = tl.minimum(H-1.,tl.floor(y+ey)).to(tl.int32)
    tx, ty = x0//TILE, y0//TILE
    cols, rows = x1//TILE-tx+1, y1//TILE-ty+1
    visible = (z > .01) & (det > 0) & (x1 >= x0) & (y1 >= y0)
    tl.store(bounds+i,tx,valid)
    tl.store(bounds+N+i,ty,valid)
    tl.store(bounds+2*N+i,tl.maximum(cols,1),valid)
    tl.store(counts+i,tl.where(visible,cols*rows,0),valid)


@triton.jit
def _bin(bounds, counts, ends, depths, keys, ids, N: tl.constexpr, TILE_COLS: tl.constexpr,
         BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    valid = i < N
    count = tl.load(counts+i,valid,0)
    start = tl.load(ends+i,valid,0)-count
    tx = tl.load(bounds+i,valid,0)
    ty = tl.load(bounds+N+i,valid,0)
    cols = tl.load(bounds+2*N+i,valid,1)
    # All visible depths are positive, so float bit order is also depth order.
    depth_bits = tl.load(depths+i,valid,0).to(tl.uint32,bitcast=True).to(tl.int64)
    for j in range(tl.max(count,0)):
        tile = (ty+j//cols)*TILE_COLS + tx+j%cols
        tl.store(keys+start+j,(tile.to(tl.int64)<<32) | depth_bits,j<count)
        tl.store(ids+start+j,i,j<count)


@triton.jit
def _composite(projected, ids, tile_starts, image, N: tl.constexpr, W: tl.constexpr,
               H: tl.constexpr, TILE: tl.constexpr, GROUP: tl.constexpr):
    tile = tl.program_id(0)
    pixel = tl.arange(0,TILE*TILE)
    lane = tl.arange(0,GROUP)
    cols: tl.constexpr = triton.cdiv(W,TILE)
    px = tile%cols*TILE + pixel%TILE
    py = tile//cols*TILE + pixel//TILE
    start, end = tl.load(tile_starts+tile), tl.load(tile_starts+tile+1)
    trans = tl.full((TILE*TILE,),1.,tl.float32)
    red = tl.full((TILE*TILE,),0.,tl.float32)
    green = tl.full((TILE*TILE,),0.,tl.float32)
    blue = tl.full((TILE*TILE,),0.,tl.float32)
    for j in range(start,end,GROUP):
        live = j+lane < end
        idx = tl.load(ids+j+lane,live,0)
        p = projected+idx
        dx = px[:,None]-tl.load(p)[None,:]
        dy = py[:,None]-tl.load(p+N)[None,:]
        d = (tl.load(p+2*N)[None,:]*dx*dx + tl.load(p+3*N)[None,:]*dx*dy
             + tl.load(p+4*N)[None,:]*dy*dy)
        alpha = tl.where(live[None,:] & (d<=9),tl.load(p+8*N)[None,:]*tl.exp(-.5*d),0.)
        inclusive = tl.cumprod(1.-alpha,axis=1)
        prev = tl.broadcast_to(tl.maximum(lane-1,0)[None,:],(TILE*TILE,GROUP))
        exclusive = tl.where(lane[None,:]==0,1.,tl.gather(inclusive,prev,axis=1))
        weight = trans[:,None]*exclusive*alpha
        red += tl.sum(weight*tl.load(p+5*N)[None,:],axis=1)
        green += tl.sum(weight*tl.load(p+6*N)[None,:],axis=1)
        blue += tl.sum(weight*tl.load(p+7*N)[None,:],axis=1)
        trans *= tl.sum(tl.where(lane[None,:]==GROUP-1,inclusive,0.),axis=1)
    ptr = image+3*(py*W+px)
    keep = (px<W) & (py<H)
    tl.store(ptr,(tl.minimum(1.,red+.152*trans)*255+.5).to(tl.uint8),keep)
    tl.store(ptr+1,(tl.minimum(1.,green+.164*trans)*255+.5).to(tl.uint8),keep)
    tl.store(ptr+2,(tl.minimum(1.,blue+.161*trans)*255+.5).to(tl.uint8),keep)


class MugRenderer:
    def __init__(self, path, width, height):
        points = load_splats(path)
        with np.load(path.with_suffix(".npz")) as track:
            self.poses = torch.tensor(track["camera_to_world"],device="cuda",dtype=torch.float32)
            self.focal = width/(2*math.tan(float(track["horizontal_fov"])/2))
        self.width, self.height, self.n = width, height, len(points)
        variance = np.exp(2*points["scale_0"])
        channels = [points[k] for k in ("x","y","z","nx","ny","nz")]
        channels.extend(.5+.28209479177387814*points[f"f_dc_{k}"] for k in range(3))
        channels.extend(points[f"f_rest_{k}"] for k in range(9))
        channels.extend((variance,np.exp(2*points["scale_2"])-variance,1/(1+np.exp(-points["opacity"]))))
        self.points = torch.as_tensor(np.stack(channels),device="cuda")
        self.projected = torch.empty((10,self.n),dtype=torch.float32,device="cuda")
        self.bounds = torch.empty((3,self.n),dtype=torch.int32,device="cuda")
        self.counts = torch.empty_like(self.bounds[0])
        self.tile = 8
        self.tile_cols = triton.cdiv(width,self.tile)
        self.tiles = self.tile_cols*triton.cdiv(height,self.tile)
        self.tile_keys = torch.arange(self.tiles+1,dtype=torch.int64,device="cuda") << 32
        self.image = torch.empty((height,width,3),dtype=torch.uint8,device="cuda")

    def render(self, pose):
        n = self.n
        _project[(triton.cdiv(n,128),)](self.points,pose,self.projected,self.bounds,self.counts,
                                       n,self.width,self.height,self.focal,self.tile,128)
        ends = self.counts.cumsum(0,dtype=torch.int32)
        length = int(ends[-1].item())
        keys = torch.empty(length,dtype=torch.int64,device="cuda")
        ids = torch.empty(length,dtype=torch.int32,device="cuda")
        _bin[(triton.cdiv(n,64),)](self.bounds,self.counts,ends,self.projected[9],keys,ids,
                                   n,self.tile_cols,64)
        sorted_keys, permutation = torch.sort(keys)
        starts = torch.searchsorted(sorted_keys,self.tile_keys,out_int32=True)
        sorted_ids = ids[permutation]
        _composite[(self.tiles,)](self.projected,sorted_ids,starts,self.image,n,self.width,
                                  self.height,self.tile,16,num_warps=4)
        return self.image


def run(args):
    renderer = MugRenderer(args.ply,args.width,args.height)
    poses = tuple(renderer.poses.unbind())
    for pose in poses:
        renderer.render(pose)
    torch.cuda.synchronize()
    times = []
    for _ in range(args.runs):
        for pose in poses:
            start = time.perf_counter()
            renderer.render(pose)
            torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
    print(f"{torch.cuda.get_device_name()} | {renderer.n} splats | {args.width} x {args.height}")
    print(f"{len(times)} frames | {1/np.mean(times):.2f} fps | mean {np.mean(times)*1000:.2f} ms "
          f"| p95 {np.percentile(times,95)*1000:.2f} ms")
    if args.reference_dir:
        count, changed, total_error, largest = 0, 0, 0, 0
        for path in sorted(args.reference_dir.glob("cpu-*.npy")):
            pose = poses[int(path.stem.split("-")[-1])]
            error = np.abs(renderer.render(pose).cpu().numpy().astype(np.int16)-np.load(path))
            total_error += error.sum()
            changed += np.count_nonzero(error)
            largest = max(largest,int(error.max()))
            count += error.size
        if count == 0:
            raise ValueError("No cpu-*.npy reference frames found")
        print(f"CPU comparison: max {largest}/255 | mean {total_error/count:.6f}/255 "
              f"| {100*(1-changed/count):.5f}% of channels identical")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply",type=Path)
    parser.add_argument("--width",type=int,default=960)
    parser.add_argument("--height",type=int,default=540)
    parser.add_argument("--runs",type=int,default=3)
    parser.add_argument("--reference-dir",type=Path)
    args = parser.parse_args()
    if min(args.width,args.height,args.runs)<1:
        parser.error("width, height and runs must be positive")
    run(args)
