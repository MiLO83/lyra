# UVW Voxel Raymarcher (Lyra 2 Lite preview)

Single-file WebGL2 demo of the realtime-render half of the Lyra-2-Lite pipeline.
Implements per-pixel DDA voxel raymarching with a 256³ procedural test atlas.

## Photoreal mug and Gaussian playback

Run these commands from this directory with Blender 4.5 LTS and FFmpeg.
The Cycles scene builds its own geometry, lighting and materials. The
Gaussian baker uses the resulting images and known cameras as its input.

```sh
mkdir -p frames
blender -b --factory-startup --python-exit-code 1 --python render_enamel_mug.py -o frames/frame_ -F PNG -a
ffmpeg -framerate 24 -i frames/frame_%04d.png -frames:v 120 -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart enamel-orbit.mp4
blender -b --factory-startup --python-exit-code 1 --python render_enamel_mug.py --python bake_mug_splats.py -- frames enamel-mug.ply
uv run --no-project --python 3.11 --with numpy --with numba python render_mug_splats.py enamel-mug.ply enamel-splats.mp4
```

The PLY holds tangent-aligned Gaussians with first-order spherical harmonic
color. Its NPZ companion holds the camera path. The baker uses twelve views
for fitting and four different views to compare appearance errors on matched
surface cells. The splat video shows the observed part of the mug on a neutral
background. The reference video includes the windowsill and garden.

To benchmark the same 38,441 splats with CUDA, run `python bench_mug_splats_cuda.py enamel-mug.ply` in this directory with PyTorch, Triton, NumPy and Numba installed. Use `--width 1920 --height 1080` for the larger frame. The benchmark includes projection, sorting, compositing and per-frame GPU synchronization. It excludes display, video encoding and the warm-up pass.

## Generate a small scene from one image

[Watch the mug camera move](single-image-mug/world.mp4) or download the [Gaussian PLY](single-image-mug/world.ply) and its [camera track](single-image-mug/world.npz). The only scene input was [this mug still](enamel-orbit.png). The camera moves about six degrees to either side of the source view. Wider moves can reveal stretched surfaces and gaps around edges. The single view supplies no observations of the far side of the mug.

From this directory, use a Python environment with NumPy, SciPy, Pillow, PyTorch, torchvision, Transformers 5, huggingface_hub and onnxruntime. For the CUDA video preview also install Triton, Numba and FFmpeg. Triton needs a C compiler and matching Python headers.

```sh
python image_to_world.py enamel-orbit.png single-image-mug --preview
```

For another image, set `--point X Y` to a point inside the main foreground object. Coordinates run from 0 to 1, from the top left. The default selects the center. Omit `--preview` to build the PLY and camera track on a CPU or GPU.

The exporter estimates relative depth, segments the foreground and paints the hidden background and image margins once. It projects both layers into the same camera space using an assumed 58° horizontal field of view. Splats keep fixed positions and colors during playback. You can inspect the [foreground mask](single-image-mug/foreground.png) and [completed background](single-image-mug/background.jpg). The shadows from the input can remain visible in the completed background.

On first use the script downloads pinned revisions of three Apache-2.0 models. [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) · [Segment Anything ViT-B](https://huggingface.co/facebook/sam-vit-base) · [LaMa ONNX](https://huggingface.co/Carve/LaMa-ONNX)

## Render the CUDA scrolling window

From the `Lyra-2` directory, run the following with a CUDA-enabled PyTorch
environment containing Triton, NumPy and Pillow. Triton's first run also
requires a C compiler and matching Python development headers.

```sh
python -m lyra_2_lite.voxel_renderer.render_spatial_window \
    --grid 512 --width 1920 --height 1080 --output window-mug.png
```

To render the original ten-second voxel video from the same directory as the command above, run `python -m lyra_2_lite.voxel_renderer.render_voxel_orbit window-mug-orbit.mp4`. FFmpeg must be on the path.

The script bakes a synthetic mug and windowsill into RGBA voxels and casts
one first-hit ray through the center of each output pixel. It renders again
after evicting the whole window to RAM and reloading it, then checks the
images for exact equality. The reported median covers seven warm GPU draws.
Scene creation, transfers and PNG encoding take additional time.

Grid sizes of 128, 256, 512 and 1024 cells per axis use 8 MiB, 64 MiB,
512 MiB and 4 GiB of GPU voxel storage, respectively. The renderer also
uses output buffers and host memory for modified chunks. The browser demo
below uses its own procedural scenes.

### Use the mug orbit as Lyra-2 input

From `Lyra-2`, export a first frame, its measured camera-Z depth, camera
intrinsics, captions, and 161 poses tracing the ten-second loop at 16 fps.
Depth and camera translations use the same world units. Sky pixels have zero
depth. Run the exporter and inference in separate processes so the 4 GiB
voxel window is released before the generator loads.

```sh
scene=lyra_2_lite/voxel_renderer/mug-lyra
python -m lyra_2_lite.voxel_renderer.export_lyra_orbit "$scene"
python -m lyra_2._src.inference.lyra2_custom_traj_inference \
    --input_image_path "$scene/first_frame.png" \
    --trajectory_path "$scene/trajectory.npz" \
    --captions_path "$scene/captions.json" \
    --use_trajectory_depth --pose_scale 1 --resolution 480,832 \
    --fps 16 --num_frames 161 --experiment lyra2 \
    --checkpoint_dir checkpoints/model --output_path outputs/mug-lyra \
    --lora_paths checkpoints/lora/realism_boost.safetensors checkpoints/lora/detail_enhancer.safetensors \
    --lora_weights 0.4 0.4 \
    --low-vram int4 --offload --offload_when_prompt --offload_da3_diffusion
```

Inference requires the Lyra environment and checkpoints. The exported PNG
has the voxel scene's baked colors. To condition on a photographic appearance,
pass a photorealistic first frame registered to that same camera and geometry.
The measured depth seeds frame zero. Later cache updates use Lyra's usual DA3
path, so the generated views can depart from the voxel surfaces.

## Usage

Open `index.html` in any modern browser (Chrome / Edge / Firefox).
No build step, no server, no dependencies.

```
L-drag    orbit
R-drag    pan
wheel     zoom along view direction
WASD      fly forward / strafe
Q / E     up / down
1 / 2 / 3 swap procedural scene
```

## What it proves

The runtime side of the offline-bake / online-render split from
[LYRA2_V2_PROPOSAL §6.6](../../LYRA2_PROPOSAL.md):

- **DDA (Amanatides & Woo, 1987) voxel traversal** — exactly one voxel per
  step, no over/undersampling
- **Per-pixel ray** — each screen pixel independently casts a ray; no
  triangle rasterization, no LOD pop-in
- **First-hit shading** — early termination at the first occupied voxel
  (the natural depth-buffer / occlusion-cull baked into the algorithm)
- **Face-normal shading + distance fog** — minimum viable lighting; in
  the real pipeline this is replaced by baked PBR / lightmaps in the
  voxel's RGBA channels

## Frustum culling (added v2)

Chunk-level frustum culling is now active. The 256³ world is divided
into a 16×16×16 grid of 16³-voxel chunks (4,096 chunks total). Each
frame:

1. JS computes the 6 frustum planes from the camera (near / far / 4 sides)
2. JS tests each chunk's AABB against the planes via the p-vertex test
3. Visible chunks set their bit in a 4,096-bit (128-int) bitmap
4. Bitmap uploaded as a uniform array
5. Shader checks `chunkVisible(v / CHUNK_SIZE)` before sampling

Press <kbd>F</kbd> to toggle frustum culling on/off and watch the fps
counter swing. Press <kbd>G</kbd> to paint culled chunks solid red — you
can see exactly which volumes the algorithm skipped.

Typical observation: at standard FOV from outside the grid, ~80-95% of
chunks are culled in a single frame, which lifts fps proportionally on
the more-expensive scenes. This is the same algorithm a production
chunk-streamer uses to decide what to load from disk, just applied to
shader work in this demo.

## What's not in this demo (but is in the architecture)

This file uses a **procedural** voxel sampler in the fragment shader.
The production pipeline replaces `sampleVoxel(ivec3 v)` with a 3D-texture
lookup:

```glsl
uniform sampler3D uAtlas;            // 256³ RGBA8 uvw atlas
vec4 sampleVoxel(ivec3 v) {
    return texture(uAtlas, (vec3(v) + 0.5) / 256.0);
}
```

Three.js-shaped integration:
- Chunk streaming from NVMe (4096³ atlas tiled as 16×16×16 chunks)
- Frustum culling at chunk granularity
- VRAM cache of last ~200 chunks (~6 GB)
- 1-bit occupancy bitmap pre-pass to skip empty space at 8 voxels/byte

## Scenes (numbered 1-3)

1. **procedural-island** — sand floor + sea + central tower + palm ring +
   scattered rocks. Demonstrates the kind of bounded-scene output we'd
   get per Lyra 2 Lite chunk.
2. **stepped-tower** — a single tapered tower 240 voxels tall, sky
   elsewhere. Tests vertical range + sparse occupancy.
3. **caverns** — multi-octave 3D hash noise with thresholded occupancy.
   Tests dense, irregular topology + emissive crystal placement.

## Performance targets

On RTX 5060 Ti at 1080p (canvas internally renders at half-res, then
the browser scales up — same as standard game-engine practice):

| Scene | Avg ms/frame | Target fps |
|---|---:|---:|
| procedural-island | ~3-5 ms | 60+ |
| stepped-tower | ~2-3 ms | 60+ |
| caverns | ~4-6 ms | 60+ |

A 256³ scene fits entirely in shader-procedural sampling. A 4096³ scene
needs the 3D-texture path and the chunk streaming layer (~6 GB VRAM
working set, ~1-2 GB/s NVMe streaming for typical movement).

## Why DDA over fixed-step raymarching

Fixed-step raymarching (`pos += rd * stepSize`) over/undersamples voxels
and produces aliasing or holes. DDA computes the exact `t` at which the
ray crosses each voxel face and advances by exactly that much — every
ray visits every voxel it should, and only the voxels it should.
Original paper: [Amanatides & Woo 1987](https://www.cse.yorku.ca/~amana/research/grid.pdf).
