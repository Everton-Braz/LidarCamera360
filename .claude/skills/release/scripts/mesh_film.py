"""blender -b --factory-startup -P mesh_film.py -- <mesh.glb> <path.npz> <out dir> <look: tex|clay> <start> <stop> <step> [scale %]

Renders the mesh along a camera path from camera_path.py, 1920x1080 JPEG frames. Textures are shown unlit (the photos
already carry the light); clay is shaded by the normal alone, without shadows. Use scale 25 and a big step for drafts."""
import bpy, sys, numpy as np, math, time
from mathutils import Vector
glb, path, out, look, a, b, step = sys.argv[sys.argv.index('--') + 1:][:7]
rest = sys.argv[sys.argv.index('--') + 8:]
scale = int(rest[0]) if rest else 100
bpy.ops.wm.read_factory_settings(use_empty=True)
t = time.time(); bpy.ops.import_scene.gltf(filepath=glb); print('import', round(time.time() - t), 's', flush=True)
obs = [o for o in bpy.data.objects if o.type == 'MESH']
for o in obs:
    print(o.name, len(o.data.polygons), [round(v, 1) for v in o.dimensions], 'mats', len(o.data.materials))
    o.data.polygons.foreach_set('use_smooth', np.full(len(o.data.polygons), look == 'clay', bool))
for m in bpy.data.materials:
    m.use_backface_culling = True
    nt = m.node_tree
    if nt is None: continue
    img = next((n for n in nt.nodes if n.type == 'TEX_IMAGE'), None)
    outn = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
    if look == 'tex':
        e = nt.nodes.new('ShaderNodeEmission')
        if img: nt.links.new(img.outputs['Color'], e.inputs['Color'])
        nt.links.new(e.outputs['Emission'], outn.inputs['Surface'])
    else:
        # shaded by the surface normal alone: no shadows, so closed courtyards stay readable
        geo = nt.nodes.new('ShaderNodeNewGeometry'); lw = nt.nodes.new('ShaderNodeLayerWeight'); lw.inputs['Blend'].default_value = 0.5
        def math_node(op, *ins):
            n = nt.nodes.new('ShaderNodeMath'); n.operation = op
            for k, v in enumerate(ins):
                if hasattr(v, 'is_output'): nt.links.new(v, n.inputs[k])
                else: n.inputs[k].default_value = v
            return n.outputs[0]
        def lamb(v, gain):
            n = nt.nodes.new('ShaderNodeVectorMath'); n.operation = 'DOT_PRODUCT'
            nt.links.new(geo.outputs['Normal'], n.inputs[0]); n.inputs[1].default_value = Vector(v).normalized()
            return math_node('MULTIPLY', math_node('MULTIPLY_ADD', n.outputs['Value'], 0.5, 0.5), gain)
        lit = math_node('ADD', lamb((0.5, 0.75, 0.6), 0.42), lamb((-0.85, -0.2, 0.4), 0.22))
        lit = math_node('MULTIPLY', lit, math_node('SUBTRACT', 1.0, math_node('MULTIPLY', lw.outputs['Facing'], 0.55)))
        lit = math_node('POWER', math_node('MULTIPLY', lit, 1.25), 1.5)
        mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
        nt.links.new(lit, mix.inputs[0]); mix.inputs[6].default_value = (0.010, 0.020, 0.028, 1); mix.inputs[7].default_value = (0.80, 0.90, 0.93, 1)
        e = nt.nodes.new('ShaderNodeEmission'); nt.links.new(mix.outputs[2], e.inputs['Color'])
        nt.links.new(e.outputs[0], outn.inputs['Surface'])
sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1920, 1080, scale
sc.eevee.taa_render_samples = 16
sc.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.0040, 0.0052, 0.0075, 1); bg.inputs[1].default_value = 1.0
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co
z = np.load(path); cam.sensor_width = 36; cam.lens = 18 / math.tan(math.radians(float(z['hfov'])) / 2); cam.clip_start = 0.05; cam.clip_end = 500
sc.render.image_settings.file_format = 'JPEG'; sc.render.image_settings.quality = 95
for f in range(int(a), int(b), int(step)):
    e, g = Vector(z['eye'][f]), Vector(z['target'][f])
    co.location = e; co.rotation_euler = (g - e).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'{out}/{f:05d}.jpg'; t = time.time()
    bpy.ops.render.render(write_still=True); print('frame', f, round(time.time() - t, 2), flush=True)
