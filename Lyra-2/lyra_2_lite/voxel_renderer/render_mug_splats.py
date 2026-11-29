# SPDX-License-Identifier: Apache-2.0
"""Render the exported mug Gaussian PLY and companion camera NPZ without Blender."""
import argparse
import math
from pathlib import Path
import subprocess

import numpy as np
from numba import njit


def load_splats(path):
    names = []
    with path.open("rb") as stream:
        for line in stream:
            if line.startswith(b"element vertex"):
                count = int(line.split()[-1])
            elif line.startswith(b"property float "):
                names.append(line.split()[-1].decode())
            elif line == b"end_header\n":
                break
        return np.fromfile(stream, dtype=[(k,"<f4") for k in names], count=count)


@njit
def composite(x, y, a, b, c, rgb, opacity, order, width, height):
    image = np.empty((height,width,3),dtype=np.float32)
    image[:] = np.array([.152,.164,.161],dtype=np.float32)
    for i in order:
        determinant = a[i]*c[i]-b[i]*b[i]
        if determinant <= 0:
            continue
        ex, ey = 3*math.sqrt(a[i]), 3*math.sqrt(c[i])
        for row in range(max(0,math.ceil(y[i]-ey)),min(height,math.floor(y[i]+ey)+1)):
            dy = row-y[i]
            for col in range(max(0,math.ceil(x[i]-ex)),min(width,math.floor(x[i]+ex)+1)):
                dx = col-x[i]
                d = (c[i]*dx*dx-2*b[i]*dx*dy+a[i]*dy*dy)/determinant
                if d > 9:
                    continue
                weight = opacity[i]*math.exp(-.5*d)
                for ch in range(3):
                    image[row,col,ch] += weight*(rgb[i,ch]-image[row,col,ch])
    return (np.clip(image,0,1)*255+.5).astype(np.uint8)


def render(path, output):
    points = load_splats(path)
    def cols(names):
        return np.column_stack([points[n] for n in names])
    xyz = cols(("x","y","z"))
    normal = cols(("nx","ny","nz"))
    dc = .5+.28209479177387814*cols([f"f_dc_{i}" for i in range(3)])
    slopes = cols([f"f_rest_{i}" for i in range(9)]).reshape(-1,3,3)
    var = np.exp(2*points["scale_0"])
    extra = np.exp(2*points["scale_2"]) - var
    opacity = 1/(1+np.exp(-points["opacity"]))
    track = np.load(path.with_suffix(".npz"))
    width,height=960,540
    focal = width/(2*math.tan(float(track["horizontal_fov"])/2))
    cmd = ["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24",
           "-video_size",f"{width}x{height}","-framerate",str(int(track["fps"])),"-i","pipe:0",
           "-vf","scale=out_color_matrix=bt709:out_range=tv","-c:v","libx264","-crf","16",
           "-pix_fmt","yuv420p","-colorspace","bt709","-color_trc","bt709","-color_primaries","bt709",
           "-movflags","+faststart",str(output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for camera in track["camera_to_world"]:
            right, down, forward = camera[:3,:3].T * np.array([[1],[-1],[-1]])
            delta = xyz-camera[:3,3]
            z = delta@forward
            valid = z > .01
            safe = np.maximum(z,.01)
            u, v = delta@right/safe, delta@down/safe
            x = focal*u+(width-1)/2
            y = focal*v+(height-1)/2
            # Project the tangent-aligned 3D covariance into its screen-space ellipse.
            jx = (focal/safe)[:,None]*(right-u[:,None]*forward)
            jy = (focal/safe)[:,None]*(down-v[:,None]*forward)
            def dot(a,b):
                return np.einsum("ni,ni->n",a,b)
            nx, ny = dot(normal,jx), dot(normal,jy)
            a = var*dot(jx,jx)+extra*nx*nx+.25
            b = var*dot(jx,jy)+extra*nx*ny
            c = var*dot(jy,jy)+extra*ny*ny+.25
            directions = delta/np.linalg.norm(delta,axis=1,keepdims=True)
            dx,dy,dz = directions.T
            sh = .4886025119029199*np.stack((-dy,dz,-dx),axis=1)
            rgb = np.clip(dc+np.einsum("nij,nj->ni",slopes,sh),0,1)
            order = np.flatnonzero(valid)[np.argsort(z[valid])[::-1]]
            frame = composite(x,y,a,b,c,rgb,opacity,order,width,height)
            enc.stdin.write(memoryview(frame))
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply",type=Path)
    parser.add_argument("video",type=Path)
    args=parser.parse_args()
    render(args.ply,args.video)
