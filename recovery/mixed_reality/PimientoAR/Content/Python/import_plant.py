"""Import the source FBX and build a basic single-plant preview level."""

import os
import unreal


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
REPO_DIR = os.path.abspath(os.path.join(PROJECT_DIR, "../../.."))
FBX_PATH = os.path.join(REPO_DIR, "high_poly_pimiento_plant.fbx")
MESH_DIR = "/Game/Pimiento"
LEVEL_PATH = "/Game/Maps/PlantPreview"


def log(message):
    unreal.log("PimientoAR: " + str(message))


if not os.path.isfile(FBX_PATH):
    raise RuntimeError("Source FBX not found: " + FBX_PATH)

task = unreal.AssetImportTask()
task.filename = FBX_PATH
task.destination_path = MESH_DIR
task.destination_name = "SM_HighPolyPimientoPlant"
task.automated = True
task.replace_existing = True
task.save = True
task.options = unreal.FbxImportUI()
task.options.import_as_skeletal = False
task.options.import_materials = True
task.options.import_textures = True
task.options.static_mesh_import_data.import_uniform_scale = 1.0
unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])

mesh = unreal.load_asset(MESH_DIR + "/SM_HighPolyPimientoPlant")
if not mesh:
    log("Imported paths: " + repr(task.imported_object_paths))
    raise RuntimeError("FBX import did not produce the expected static mesh")

unreal.EditorLevelLibrary.new_level(LEVEL_PATH)

plant = unreal.EditorLevelLibrary.spawn_actor_from_object(
    mesh, unreal.Vector(0.0, 0.0, 0.0)
)
plant.set_actor_label("High Poly Pimiento Plant")
# The FBX's local coordinates are in meters (about 2 units tall); use a 100x
# actor scale to display those coordinates as Unreal centimeters.
plant.set_actor_scale3d(unreal.Vector(100.0, 100.0, 100.0))
# This FBX's local origin is offset from the plant: center its XY bounds while
# keeping its lowest point at the ground plane.
bounds = mesh.get_bounds()
plant.set_actor_location(unreal.Vector(-bounds.origin.x * 100.0, -bounds.origin.y * 100.0, 0.0), False, True)

plane = unreal.EditorLevelLibrary.spawn_actor_from_class(
    unreal.StaticMeshActor,
    unreal.Vector(0.0, 0.0, -2.0),
    unreal.Rotator(0.0, 0.0, 0.0),
)
plane_component = plane.get_component_by_class(unreal.StaticMeshComponent)
plane_component.set_static_mesh(unreal.load_asset("/Engine/BasicShapes/Plane"))
plane.set_actor_scale3d(unreal.Vector(10.0, 10.0, 1.0))
plane.set_actor_label("Preview Ground")

unreal.EditorLevelLibrary.spawn_actor_from_class(
    unreal.DirectionalLight,
    unreal.Vector(0.0, 0.0, 400.0),
    unreal.Rotator(-45.0, -25.0, 0.0),
)

# Camera faces +X toward the plant. This is the initial fixed viewpoint for
# the live-camera registration experiment.
camera = unreal.EditorLevelLibrary.spawn_actor_from_class(
    unreal.CameraActor,
    unreal.Vector(-400.0, 0.0, 110.0),
    unreal.Rotator(0.0, 0.0, 0.0),
)
camera.set_actor_label("AR Preview Camera")

unreal.EditorLoadingAndSavingUtils.save_current_level()
unreal.EditorAssetLibrary.save_asset(MESH_DIR + "/SM_HighPolyPimientoPlant")
log("Created PlantPreview and imported one plant from " + FBX_PATH)
