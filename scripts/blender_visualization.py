import bpy

bpy.ops.import_scene.obj(filepath="outputs/nerf/model.obj")

bpy.ops.object.light_add(type='SUN')

bpy.ops.object.camera_add()

bpy.ops.render.render(write_still=True)