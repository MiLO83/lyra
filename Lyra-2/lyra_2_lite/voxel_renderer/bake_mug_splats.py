# SPDX-License-Identifier: Apache-2.0
"""Bake an observed-surface 3D Gaussian PLY from the enamel scene and Cycles frames.

Run after render_enamel_mug.py in the same Blender process. Pass the frame
directory and destination PLY after --. No trained model or rasterizer needed.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

STEP = 4
CELL = .0018
SH0 = .28209479177387814
SH1 = .4886025119029199
scene = bpy.context.scene


def sample_view(frame, folder):
    scene.frame_set(frame)
    camera = scene.camera
    graph = bpy.context.evaluated_depsgraph_get()
    image = bpy.data.images.load(str(folder / f"frame_{frame:04}.png"))
    w, h = image.size
    pixels = np.empty(h*w*4, np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(h,w,4)[:, :, :3]
    # foreach_get on these byte-backed PNGs yields normalized display RGB.
    bpy.data.images.remove(image)
    corners = camera.data.view_frame(scene=scene)
    left, right = min(p.x for p in corners), max(p.x for p in corners)
    bottom, top = min(p.y for p in corners), max(p.y for p in corners)
    rot = camera.matrix_world.to_3x3()
    eye = camera.matrix_world.translation
    samples = []
    for y in range(STEP//2,h,STEP):
        py = bottom + (y+.5)/h*(top-bottom)
        for x in range(STEP//2,w,STEP):
            px = left + (x+.5)/w*(right-left)
            ray = (rot @ Vector((px,py,corners[0].z))).normalized()
            hit, point, normal, _, obj, _ = scene.ray_cast(graph,eye,ray)
            if hit and (obj.name in {"Enamel camp mug","Enamel handle","Coffee meniscus"}
                        or obj.name.startswith("Sphere")):
                samples.append((*point,*normal,*ray,*pixels[y,x]))
    return np.asarray(samples, dtype=np.float32)


def addresses(samples):
    # Keep the two sides of thin walls separate in a shared voxel.
    pos = np.floor(samples[:,:3]/CELL).astype(np.int64) + 1024
    normals = samples[:,3:6]
    axis = np.argmax(np.abs(normals),axis=1)
    side = 2*axis + (normals[np.arange(len(samples)),axis] < 0)
    return ((pos[:,0]*2048 + pos[:,1])*2048 + pos[:,2])*6 + side


def features(s):
    dx,dy,dz = s[:,6:9].T
    return SH1*np.stack((-dy,dz,-dx),axis=1)


def fit(samples):
    keys, group, count = np.unique(addresses(samples), return_inverse=True, return_counts=True)
    def average(values):
        result = np.zeros((len(keys),*values.shape[1:]),np.float64)
        np.add.at(result,group,values)
        return result/count.reshape((-1,)+(1,)*(values.ndim-1))
    xyz = average(samples[:,:3])
    normal = average(samples[:,3:6])
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
    design = features(samples)
    colors = samples[:,9:12]
    mean_x, mean_c = average(design), average(colors)
    x, c = design-mean_x[group], colors-mean_c[group]
    cov = average(x[:,:,None]*x[:,None,:])
    cross = average(x[:,:,None]*c[:,None,:])
    # Regularize poorly observed directions on the limited camera arc.
    slopes = np.linalg.solve(cov + .001*np.eye(3), cross)
    intercept = mean_c - np.einsum("ni,nij->nj", mean_x, slopes)
    return keys, xyz, normal, mean_c, intercept, slopes


def write_ply(path, xyz, normals, dc, slopes):
    # Quaternion rotating local Z (thin axis) onto the observed surface normal.
    q = np.column_stack((1+normals[:,2],-normals[:,1],normals[:,0],np.zeros(len(xyz))))
    q[np.linalg.norm(q,axis=1)<1e-5] = [0,1,0,0]
    q /= np.linalg.norm(q,axis=1,keepdims=True)
    opacity = np.full((len(xyz),1),math.log(.90/.10))
    scales = np.tile(np.log([CELL*.82,CELL*.82,CELL*.20]),(len(xyz),1))
    values = np.column_stack((xyz,normals,(dc-.5)/SH0,slopes.transpose(0,2,1).reshape(-1,9),
                              opacity,scales,q)).astype("<f4")
    names = ["x","y","z","nx","ny","nz"]
    for prefix, n in [("f_dc",3),("f_rest",9)]:
        names.extend(f"{prefix}_{i}" for i in range(n))
    names.extend(["opacity","scale_0","scale_1","scale_2","rot_0","rot_1","rot_2","rot_3"])
    with path.open("wb") as stream:
        stream.write(("ply\nformat binary_little_endian 1.0\nelement vertex "+str(len(xyz))+"\n"+
                      "".join("property float "+name+"\n" for name in names)+"end_header\n").encode())
        values.tofile(stream)


def run(folder, path):
    training = np.concatenate([sample_view(i,folder) for i in range(1,121,10)])
    keys, xyz, norms, avg, intercept, slopes = fit(training)
    write_ply(path,xyz,norms,intercept,slopes)
    cameras = []
    for frame in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(frame)
        cameras.append(np.array(scene.camera.matrix_world))
    np.savez(path.with_suffix(".npz"), camera_to_world=np.stack(cameras),
             horizontal_fov=scene.camera.data.angle_x, fps=scene.render.fps)
    held = np.concatenate([sample_view(i,folder) for i in (6,36,66,96)])
    held_keys = addresses(held)
    idx = np.searchsorted(keys,held_keys).clip(max=len(keys)-1)
    visible = keys[idx] == held_keys
    group = idx[visible]
    colors = held[visible,9:12]
    prediction = intercept[group] + np.einsum("ni,nij->nj",features(held[visible]),slopes[group])
    for label, predicted in [("single RGB",avg[group]),("directional RGB",prediction)]:
        print(f"{label} held-out color MAE: {255*np.abs(predicted.clip(0,1)-colors).mean():.3f} / 255")
    print(f"{len(keys)} splats; {visible.sum()}/{len(visible)} held-out surface samples matched; {path}")


if __name__ == "__main__":
    folder, path = map(Path, sys.argv[sys.argv.index("--")+1:])
    run(folder,path)
