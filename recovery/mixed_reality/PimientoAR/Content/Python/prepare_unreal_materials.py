"""Author persistent Unreal plant materials from Unreal_Material_Recreation.md.

Run inside Unreal. Geometry rendering and procedural shading stay in Unreal.
Existing materials are preserved so the user can refine them in the editor.
"""
import unreal

DEST = '/Game/MixedReality/Materials'
LIB = unreal.MaterialEditingLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
unreal.EditorAssetLibrary.make_directory(DEST)


def color_node(material, rgb, x=-400, y=0):
    node = LIB.create_material_expression(material, unreal.MaterialExpressionConstant3Vector, x, y)
    node.set_editor_property('constant', unreal.LinearColor(*rgb, 1.))
    return node


for name, rgb, roughness in (
    ('Leaf', (.025,.15,.012), .75), ('Stem', (.035,.065,.012), .85),
    ('Green', (.025,.23,.012), .35), ('Yellow', (.7,.38,.015), .35),
    ('Red', (.5,.018,.008), .35),
):
    asset_name = 'M_Pimiento_'+name
    path = DEST+'/'+asset_name
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        continue
    material = TOOLS.create_asset(asset_name, DEST, unreal.Material, unreal.MaterialFactoryNew())
    material.set_editor_property('two_sided', name == 'Leaf')
    model = unreal.MaterialShadingModel.MSM_DEFAULT_LIT
    if name == 'Leaf':
        model = next(getattr(unreal.MaterialShadingModel, n) for n in dir(unreal.MaterialShadingModel) if 'FOLIAGE' in n)
    material.set_editor_property('shading_model', model)
    base = color_node(material, rgb)
    if name == 'Leaf':
        lighter = color_node(material, (.055,.23,.02), -400, 140)
        noise = LIB.create_material_expression(material, unreal.MaterialExpressionNoise, -600, 280)
        noise.set_editor_property('scale', .08)
        noise.set_editor_property('levels', 2)
        noise.set_editor_property('output_min', 0.)
        noise.set_editor_property('output_max', 1.)
        blend = LIB.create_material_expression(material, unreal.MaterialExpressionLinearInterpolate, -150, 0)
        LIB.connect_material_expressions(base, '', blend, 'A')
        LIB.connect_material_expressions(lighter, '', blend, 'B')
        LIB.connect_material_expressions(noise, '', blend, 'Alpha')
        base = blend
        subsurface = color_node(material, (.012,.025,.003), -150, 240)
        LIB.connect_material_property(subsurface, '', unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    LIB.connect_material_property(base, '', unreal.MaterialProperty.MP_BASE_COLOR)
    rough = LIB.create_material_expression(material, unreal.MaterialExpressionConstant, -150, 400)
    rough.set_editor_property('r', roughness)
    LIB.connect_material_property(rough, '', unreal.MaterialProperty.MP_ROUGHNESS)
    LIB.recompile_material(material)
    unreal.EditorAssetLibrary.save_loaded_asset(material)
unreal.log('PIMIENTO_MATERIALS_READY')
