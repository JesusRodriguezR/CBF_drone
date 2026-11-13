"""Prepare materials only when launching the dedicated mixed-reality bridge."""
import unreal

if '-PimientoBridge' in unreal.SystemLibrary.get_command_line():
    import prepare_unreal_materials
