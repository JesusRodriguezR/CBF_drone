using UnrealBuildTool;

public class PimientoAR : ModuleRules
{
    public PimientoAR(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new string[] {
            "Core", "CoreUObject", "Engine", "UnrealEd", "RenderCore", "RHI",
            "Json", "Sockets", "Networking"
        });
    }
}
