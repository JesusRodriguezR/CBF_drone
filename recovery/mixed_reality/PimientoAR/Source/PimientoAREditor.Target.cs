using UnrealBuildTool;
using System.Collections.Generic;

public class PimientoAREditorTarget : TargetRules
{
    public PimientoAREditorTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Editor;
        DefaultBuildSettings = BuildSettingsVersion.V2;
        ExtraModuleNames.Add("PimientoAR");
    }
}
