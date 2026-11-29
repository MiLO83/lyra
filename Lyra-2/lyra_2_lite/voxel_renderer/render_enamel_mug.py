# SPDX-License-Identifier: Apache-2.0
"""Blender 4.5 Cycles scene. Use Blender's -o DIR/frame_ -F PNG -a to render."""
import math
import random

import bpy
import numpy as np
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.render.resolution_x, scene.render.resolution_y = 1280, 720
scene.render.resolution_percentage = 100
scene.render.fps = 24
scene.frame_start, scene.frame_end = 1, 120
scene.render.image_settings.color_mode = "RGB"
scene.render.use_persistent_data = True
scene.cycles.samples = 24
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 5
prefs = bpy.context.preferences.addons["cycles"].preferences
for backend in ("OPTIX", "CUDA", "HIP", "METAL"):
    try:
        prefs.compute_device_type = backend
        prefs.refresh_devices()
        devices = [device for device in prefs.devices if device.type == backend]
        if devices:
            for device in prefs.devices:
                device.use = device in devices
            scene.cycles.device = "GPU"
            break
    except TypeError:
        continue

rng = random.Random(83)
world = bpy.data.worlds.new("Overcast daylight")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (.69, .82, 1., 1.)
world.node_tree.nodes["Background"].inputs[1].default_value = .32


def material(name, color, roughness, metal=0.):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    surface = mat.node_tree.nodes.get("Principled BSDF")
    for key, value in (("Base Color", (*color, 1)), ("Roughness", roughness), ("Metallic", metal)):
        surface.inputs[key].default_value = value
    return mat, surface


def noise(mat, scale, detail=3):
    tex = mat.node_tree.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = detail
    return tex


def bump(mat, surface, texture, strength, distance):
    tree = mat.node_tree
    n = tree.nodes.new("ShaderNodeBump")
    n.inputs["Strength"].default_value = strength
    n.inputs["Distance"].default_value = distance
    tree.links.new(texture, n.inputs["Height"])
    tree.links.new(n.outputs["Normal"], surface.inputs["Normal"])


def box(name, location, dimensions, mat, radius=.002):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    bevel = obj.modifiers.new("Soft edges", "BEVEL")
    bevel.width, bevel.segments = radius, 3
    obj.modifiers.new("Face normals", "WEIGHTED_NORMAL")
    return obj


def lathe(name, rings, materials, segments=160):
    vertices, faces = [], []
    for radius, z, _ in rings:
        for i in range(segments):
            a = 2 * math.pi * i / segments
            vertices.append((radius * math.cos(a), radius * math.sin(a), z))
    for j in range(len(rings)-1):
        for i in range(segments):
            ii = (i+1) % segments
            faces.append((j*segments+i, j*segments+ii, (j+1)*segments+ii, (j+1)*segments+i))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    for mat in materials:
        mesh.materials.append(mat)
    for poly in mesh.polygons:
        poly.material_index = rings[poly.index // segments][2]
        poly.use_smooth = True
    return obj


red, glaze = material("Oxide red vitreous enamel", (.345, .015, .009), .245)
glaze.inputs["Coat Weight"].default_value = .42
glaze.inputs["Coat Roughness"].default_value = .13
bump(red, glaze, noise(red, 180).outputs["Fac"], .16, .00021)
speckle = noise(red, 330, 2)
pigment = red.node_tree.nodes.new("ShaderNodeValToRGB")
for element, pos, color in zip(pigment.color_ramp.elements, (.20,.68),
                              ((.23,.008,.004,1),(.38,.020,.009,1))):
    element.position, element.color = pos, color
red.node_tree.links.new(speckle.outputs["Fac"], pigment.inputs[0])
red.node_tree.links.new(pigment.outputs[0], glaze.inputs["Base Color"])
cream, liner = material("Warm ivory enamel", (.82, .68, .44), .22)
liner.inputs["Coat Weight"].default_value = .36
edge, _ = material("Rolled gunmetal edge", (.16,.18,.18), .23, .85)
# Closed section: foot, tapered exterior, stripe, rolled lip, inner wall and base.
lathe("Enamel camp mug", [
    (.00001,.006,0),(.079,.006,0),(.084,.001,0),(.089,.001,0),(.093,.006,0),(.094,.013,0),
    (.111,.194,0),(.112,.206,1),(.1126,.211,0),(.1135,.224,0),
    (.1144,.229,1),(.116,.230,1),(.117,.232,2),(.117,.234,2),(.116,.236,1),
    (.113,.237,1),(.110,.236,1),(.108,.233,1),(.107,.227,1),(.105,.205,1),
    (.087,.022,1),(.084,.016,1),(.078,.014,1),(.00001,.014,1)
], [red, cream, edge])

curve = bpy.data.curves.new("Formed handle", "CURVE")
curve.dimensions = "3D"
curve.resolution_u, curve.bevel_resolution, curve.bevel_depth = 20, 6, .012
spline = curve.splines.new("BEZIER")
points = [(.101,0,.184),(.148,0,.194),(.181,0,.179),(.188,0,.145),
          (.171,0,.104),(.137,0,.071),(.096,0,.062)]
spline.bezier_points.add(len(points)-1)
for point, location in zip(spline.bezier_points, points):
    point.co = location
    point.handle_left_type = point.handle_right_type = "AUTO"
handle = bpy.data.objects.new("Enamel handle",curve)
scene.collection.objects.link(handle)
curve.materials.append(red)

coffee, liquid = material("Fresh black coffee", (.031,.011,.004), .105)
liquid.inputs["IOR"].default_value = 1.333
lathe("Coffee meniscus", [(.106,.211,0),(.1055,.2102,0),(.104,.2085,0),(.102,.2082,0),
      (.095,.2081,0),(.00001,.2081,0)], [coffee])
foam, _ = material("Amber edge bubbles", (.33,.145,.051), .24)
# Small irregular islands of bubbles at the glassy meniscus.
for cluster in range(9):
    angle = rng.uniform(0,2*math.pi)
    for _ in range(rng.randint(8,19)):
        a = angle + rng.gauss(0,.095)
        r = .102 - abs(rng.gauss(0,.002))
        s = rng.uniform(.00038,.00135)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=6, radius=s,
                                            location=(r*math.cos(a), r*math.sin(a), .20835))
        obj = bpy.context.object
        obj.scale.z = .39
        obj.data.materials.append(foam)
        for face in obj.data.polygons:
            face.use_smooth=True

oak, timber = material("Oiled quarter-sawn oak", (.24,.13,.055), .43)
tree = oak.node_tree
coords = tree.nodes.new("ShaderNodeTexCoord")
mapping = tree.nodes.new("ShaderNodeVectorMath")
mapping.operation = "MULTIPLY"
mapping.inputs[1].default_value = (2.4,115,95)
tree.links.new(coords.outputs["Object"], mapping.inputs[0])
wood = noise(oak, 1.8, 3.6)
wood.inputs["Distortion"].default_value = 1.1
tree.links.new(mapping.outputs[0], wood.inputs["Vector"])
ramp = tree.nodes.new("ShaderNodeValToRGB")
stops = [(.18,(.13,.056,.024,1)),(.37,(.24,.12,.052,1)),(.54,(.40,.225,.106,1)),(.78,(.56,.34,.18,1))]
for i,(pos,col) in enumerate(stops):
    element = ramp.color_ramp.elements[i] if i < 2 else ramp.color_ramp.elements.new(pos)
    element.position,element.color = pos,col
tree.links.new(wood.outputs["Fac"], ramp.inputs[0])
tree.links.new(ramp.outputs[0], timber.inputs["Base Color"])
bump(oak, timber, wood.outputs["Fac"], .17, .00065)
box("Oak sill", (0,.08,-.024), (3.6,.74,.048), oak, .004)

paint, _ = material("Aged blue-green sash", (.047,.12,.113), .38)
for x in [-1.17,-.54,.37,1.26]:
    box("Window stile", (x,.40,.42), (.029,.055,1.16), paint)
    box("Bead", (x,.366,.42), (.042,.015,1.16), paint)
for z in [.027,.55,1.0]:
    box("Window rail", (0,.404,z), (3.5,.068,.037), paint)
    box("Rail moulding", (0,.369,z), (3.5,.018,.047), paint)

def garden_layer(index, depth):
    """Composite elliptical Gaussian color/opacity kernels on a depth layer."""
    w,h = 1024,384
    canvas = np.zeros((h,w,4), dtype=np.float32)
    for _ in range(80):
        cx,cy = rng.uniform(-30,w+30),rng.uniform(-45,h+40)
        tone = rng.uniform(.55,1.4)
        for _ in range(22):
            x,y = cx+rng.gauss(0,31), cy+rng.gauss(0,22)
            sx,sy = rng.uniform(2,11),rng.uniform(2,8)
            x0,x1 = max(0,int(x-3*sx)),min(w,int(x+3*sx)+1)
            y0,y1 = max(0,int(y-3*sy)),min(h,int(y+3*sy)+1)
            if x0>=x1 or y0>=y1:
                continue
            yy,xx=np.ogrid[y0:y1,x0:x1]
            a=(.87*np.exp(-.5*(((xx-x)/sx)**2+((yy-y)/sy)**2)))[...,None]
            brightness = tone*rng.uniform(.7,1.4)
            color=np.array([.12,.21,.076])*brightness if index==0 else np.array([.23,.33,.19])*brightness
            tile=canvas[y0:y1,x0:x1]
            tile[:,:,:3]=color*a+tile[:,:,:3]*(1-a)
            tile[:,:,3:]=a+tile[:,:,3:]*(1-a)
    canvas[:,:,:3] /= np.maximum(canvas[:,:,3:],1e-8)
    img = bpy.data.images.new("Garden splats "+str(index),w,h,alpha=True,float_buffer=True)
    img.alpha_mode = "CHANNEL_PACKED"
    img.pixels.foreach_set(canvas.ravel())
    img.update()
    mat=bpy.data.materials.new(img.name)
    mat.use_nodes=True
    tree=mat.node_tree
    tex=tree.nodes.new("ShaderNodeTexImage")
    tex.image=img
    clear=tree.nodes.new("ShaderNodeBsdfTransparent")
    leaf=tree.nodes.new("ShaderNodeEmission")
    tree.links.new(tex.outputs["Color"],leaf.inputs["Color"])
    mix=tree.nodes.new("ShaderNodeMixShader")
    tree.links.new(tex.outputs["Alpha"],mix.inputs[0])
    tree.links.new(clear.outputs[0],mix.inputs[1])
    tree.links.new(leaf.outputs[0],mix.inputs[2])
    tree.links.new(mix.outputs[0],tree.nodes["Material Output"].inputs["Surface"])
    bpy.ops.mesh.primitive_plane_add(size=1,location=(0,depth,.50),rotation=(math.pi/2,0,0))
    plane=bpy.context.object
    plane.name=img.name
    plane.scale=(6.0,2.25,1)
    plane.data.materials.append(mat)

garden_layer(0,1.35)
garden_layer(1,2.6)

# A few forked branches in front of the foliage give the garden a readable scale.
bark, _ = material("Garden branches", (.071,.040,.021), .88)
branches = bpy.data.curves.new("Garden branch network", "CURVE")
branches.dimensions = "3D"
branches.resolution_u = 6
branches.bevel_depth, branches.bevel_resolution = .012, 2
def twig(start, direction, length, level):
    end = start + direction * length
    spline = branches.splines.new("BEZIER")
    spline.bezier_points.add(1)
    for pt, pos, rad in zip(spline.bezier_points, (start, end), (level/4, level/5)):
        pt.co, pt.radius = pos, rad
        pt.handle_left_type = pt.handle_right_type = "AUTO"
    if level > 1:
        for side in (-1, 1):
            tilt = Vector((side*rng.uniform(.22,.70), rng.uniform(-.3,.3), rng.uniform(-.15,.2)))
            twig(end, (direction+tilt).normalized(), length*rng.uniform(.64,.79), level-1)
for x in (-1.65,-.74,.63,1.44):
    twig(Vector((x,1.65,-.25)), Vector((rng.uniform(-.38,.38),0,1)).normalized(), .39, 5)
branch_obj=bpy.data.objects.new("Winter stems beyond glass",branches)
scene.collection.objects.link(branch_obj)
branches.materials.append(bark)

def softbox(name,pos,target,power,size,height,color):
    light=bpy.data.lights.new(name,"AREA")
    light.energy=power
    light.shape="RECTANGLE"
    light.size,light.size_y=size,height
    light.color=color
    obj=bpy.data.objects.new(name,light)
    scene.collection.objects.link(obj)
    obj.location=pos
    obj.rotation_euler=(Vector(target)-obj.location).to_track_quat("-Z","Y").to_euler()

softbox("Daylight through the sash",(-.55,.63,.86),(0,0,.1),32,.65,.8,(1.,.88,.73))
softbox("North window reflection",(.55,.1,.65),(0,0,.15),9,.23,.67,(.78,.88,1.))
softbox("Room bounce",(-.34,-.55,.39),(0,0,.11),5,.55,.7,(1.,.86,.74))

camera_data=bpy.data.cameras.new("39 degree vertical field")
camera=bpy.data.objects.new("Mug orbit",camera_data)
scene.collection.objects.link(camera)
scene.camera=camera
camera_data.lens=36/(2*(1280/720)*math.tan(math.radians(39)/2))
camera_data.clip_start=.01
target=Vector((.04,0,.117))
focus=bpy.data.objects.new("Focus on front enamel",None)
scene.collection.objects.link(focus)
focus.location=(.024,-.035,.148)
camera_data.dof.use_dof=True
camera_data.dof.focus_object=focus
camera_data.dof.aperture_fstop=4.8
camera_data.dof.aperture_blades=9
for frame in range(scene.frame_start,scene.frame_end+2):
    phase=2*math.pi*(frame-1)/scene.frame_end
    angle=.22+.47*math.sin(phase)
    radius=.475+.025*(1-math.cos(phase))
    camera.location=target+Vector((radius*math.sin(angle),-radius*math.cos(angle),.196+.045*math.cos(phase)))
    camera.rotation_euler=(target-camera.location).to_track_quat("-Z","Y").to_euler()
    camera.keyframe_insert("location",frame=frame)
    camera.keyframe_insert("rotation_euler",frame=frame)
scene.frame_set(1)
