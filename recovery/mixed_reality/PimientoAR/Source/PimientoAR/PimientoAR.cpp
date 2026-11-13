// Local editor bridge: receive a camera/scene request, render in Unreal,
// atomically publish straight-alpha RGBA pixels paired with the request ID.
#include "Modules/ModuleManager.h"
#include "Containers/Ticker.h"
#include "Editor.h"
#include "Engine/World.h"
#include "Engine/StaticMesh.h"
#include "Engine/StaticMeshActor.h"
#include "Engine/SceneCapture2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/StaticMeshComponent.h"
#include "Materials/MaterialInterface.h"
#include "Common/UdpSocketBuilder.h"
#include "Sockets.h"
#include "SocketSubsystem.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "UnrealClient.h"
#include "RenderingThread.h"

DEFINE_LOG_CATEGORY_STATIC(LogPimientoBridge, Log, All);

class FPimientoARModule : public IModuleInterface
{
    FSocket* Socket = nullptr;
    FTSTicker::FDelegateHandle Ticker;
    TWeakObjectPtr<ASceneCapture2D> Capture;
    TArray<TWeakObjectPtr<AStaticMeshActor>> Plants;
    FString Output;
    uint64 RenderCount = 0;

    static bool VectorField(const TSharedPtr<FJsonObject>& O, const TCHAR* Name, FVector& Out)
    {
        const TArray<TSharedPtr<FJsonValue>>* A = nullptr;
        if (!O->TryGetArrayField(Name, A) || A->Num() != 3) return false;
        Out = FVector((*A)[0]->AsNumber(), (*A)[1]->AsNumber(), (*A)[2]->AsNumber());
        return !Out.ContainsNaN();
    }

    bool Tick(float)
    {
        // Drain the socket so capture follows the most recent camera image.
        FString Latest;
        uint32 Pending = 0;
        while (Socket && Socket->HasPendingData(Pending))
        {
            TArray<uint8> Bytes;
            Bytes.SetNumUninitialized(FMath::Min(Pending, uint32(65507)) + 1);
            int32 Read = 0;
            if (!Socket->Recv(Bytes.GetData(), Bytes.Num() - 1, Read)) break;
            Bytes[Read] = 0;
            Latest = UTF8_TO_TCHAR(reinterpret_cast<const char*>(Bytes.GetData()));
        }
        if (Latest.IsEmpty() || !GEditor) return true;
        UWorld* World = GEditor->GetEditorWorldContext().World();
        if (!World) return true;
        TSharedPtr<FJsonObject> Request;
        if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Latest), Request) || !Request.IsValid()) return true;
        double W, H, Seq, Session, FX, FY, CX, CY, Height;
        if (!Request->TryGetNumberField(TEXT("width"), W) || !Request->TryGetNumberField(TEXT("height"), H)
            || !Request->TryGetNumberField(TEXT("frame_id"), Seq) || !Request->TryGetNumberField(TEXT("session"), Session)
            || !Request->TryGetNumberField(TEXT("fx"), FX) || !Request->TryGetNumberField(TEXT("fy"), FY)
            || !Request->TryGetNumberField(TEXT("cx"), CX) || !Request->TryGetNumberField(TEXT("cy"), CY)
            || !Request->TryGetNumberField(TEXT("plant_height_m"), Height)) return true;
        if (W < 16 || H < 16 || W > 1920 || H > 1920 || FX <= 0 || FY <= 0 || Height <= 0 || Height > 10) return true;
        FVector Position, Forward, Up;
        if (!VectorField(Request, TEXT("camera_cm"), Position)
            || !VectorField(Request, TEXT("forward"), Forward) || !VectorField(Request, TEXT("up"), Up)) return true;
        if (Forward.IsNearlyZero() || Up.IsNearlyZero() || FVector::CrossProduct(Forward, Up).IsNearlyZero()) return true;
        const TArray<TSharedPtr<FJsonValue>>* Bases;
        if (!Request->TryGetArrayField(TEXT("plants_cm"), Bases) || Bases->Num() > 128) return true;
        UStaticMesh* Mesh = LoadObject<UStaticMesh>(nullptr, TEXT("/Game/Pimiento/SM_HighPolyPimientoPlant.SM_HighPolyPimientoPlant"));
        if (!Mesh) return true;
        UMaterialInterface* LeafMaterial = LoadObject<UMaterialInterface>(nullptr, TEXT("/Game/MixedReality/Materials/M_Pimiento_Leaf.M_Pimiento_Leaf"));
        if (!LeafMaterial) return true; // authoring startup script has not completed yet

        if (!Capture.IsValid() || Capture->GetWorld() != World)
        {
            Plants.Empty();
            FActorSpawnParameters Params;
            Params.ObjectFlags |= RF_Transient;
            Capture = World->SpawnActor<ASceneCapture2D>(Params);
            if (!Capture.IsValid()) return true;
            Capture->SetActorLabel(TEXT("MR live camera (transient)"));
            auto* C = Capture->GetCaptureComponent2D();
            C->bCaptureEveryFrame = false;
            C->bCaptureOnMovement = false;
            C->bAlwaysPersistRenderingState = true;
            C->CaptureSource = ESceneCaptureSource::SCS_SceneColorHDR;
            C->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList;
            C->ShowFlags.SetAtmosphere(false);
            C->ShowFlags.SetFog(false);
            C->ShowFlags.SetMotionBlur(false);
            C->ShowFlags.SetTemporalAA(false);
            C->ShowFlags.SetBloom(false);
            C->ShowFlags.SetEyeAdaptation(false);
            C->ShowFlags.SetScreenSpaceReflections(false);
            auto* RT = NewObject<UTextureRenderTarget2D>(Capture.Get());
            RT->ClearColor = FLinearColor(0, 0, 0, 1); // capture stores inverse opacity
            RT->InitCustomFormat(int32(W), int32(H), PF_FloatRGBA, true);
            RT->UpdateResourceImmediate(true);
            C->TextureTarget = RT;
        }
        auto* C = Capture->GetCaptureComponent2D();
        auto* RT = C->TextureTarget.Get();
        if (RT->SizeX != int32(W) || RT->SizeY != int32(H))
        {
            RT->ResizeTarget(int32(W), int32(H));
            RT->UpdateResourceImmediate(true);
        }
        while (Plants.Num() < Bases->Num())
        {
            FActorSpawnParameters Params;
            Params.ObjectFlags |= RF_Transient;
            auto* Plant = World->SpawnActor<AStaticMeshActor>(Params);
            Plant->GetStaticMeshComponent()->SetMobility(EComponentMobility::Movable);
            Plant->GetStaticMeshComponent()->SetStaticMesh(Mesh);
            for (int32 Slot = 0; Slot < Mesh->GetStaticMaterials().Num(); ++Slot)
            {
                const FString Name = Mesh->GetStaticMaterials()[Slot].MaterialSlotName.ToString().ToLower();
                FString Kind = TEXT("Green");
                if (Name.Contains(TEXT("leaf"))) Kind = TEXT("Leaf");
                else if (Name.Contains(TEXT("stem"))) Kind = TEXT("Stem");
                else if (Name.Contains(TEXT("yellow"))) Kind = TEXT("Yellow");
                else if (Name.Contains(TEXT("red"))) Kind = TEXT("Red");
                const FString Path = FString::Printf(TEXT("/Game/MixedReality/Materials/M_Pimiento_%s.M_Pimiento_%s"), *Kind, *Kind);
                if (auto* Material = LoadObject<UMaterialInterface>(nullptr, *Path))
                    Plant->GetStaticMeshComponent()->SetMaterial(Slot, Material);
            }
            Plant->SetActorEnableCollision(false);
            Plant->SetActorLabel(FString::Printf(TEXT("MR crop %d (transient)"), Plants.Num()));
            C->ShowOnlyActors.Add(Plant);
            Plants.Add(Plant);
        }
        const FBoxSphereBounds Bounds = Mesh->GetBounds();
        const double Scale = Height * 100.0 / FMath::Max(2.0 * Bounds.BoxExtent.Z, 0.001);
        const FVector BaseOffset(Bounds.Origin.X, Bounds.Origin.Y, Bounds.Origin.Z - Bounds.BoxExtent.Z);
        for (int32 I = 0; I < Plants.Num(); ++I)
        {
            if (!Plants[I].IsValid()) continue;
            const bool Visible = I < Bases->Num();
            Plants[I]->GetStaticMeshComponent()->SetVisibility(Visible);
            if (!Visible) continue;
            const auto& A = (*Bases)[I]->AsArray();
            if (A.Num() != 3) continue;
            const FVector Base(A[0]->AsNumber(), A[1]->AsNumber(), A[2]->AsNumber());
            Plants[I]->SetActorScale3D(FVector(Scale));
            Plants[I]->SetActorLocation(Base - BaseOffset * Scale);
        }
        Capture->SetActorLocationAndRotation(Position, FRotationMatrix::MakeFromXZ(Forward, Up).Rotator());
        // UE view coordinates: right/up/forward. Reversed-Z, infinite far plane.
        C->bUseCustomProjectionMatrix = true;
        C->CustomProjectionMatrix = FMatrix(
            FPlane(2*FX/W, 0, 0, 0), FPlane(0, 2*FY/H, 0, 0),
            FPlane(2*CX/W-1, 1-2*CY/H, 0, 1), FPlane(0, 0, 0.5, 0));
        C->FOVAngle = FMath::RadiansToDegrees(2 * FMath::Atan(W / (2*FX)));
        C->CaptureScene();
        FlushRenderingCommands();
        TArray<FLinearColor> Pixels;
        if (!RT->GameThread_GetRenderTargetResource()->ReadLinearColorPixels(Pixels) || Pixels.Num() != int32(W*H)) return true;
        TArray<uint8> Bytes;
        Bytes.SetNumUninitialized(24 + Pixels.Num()*4);
        FMemory::Memcpy(Bytes.GetData(), "UEAR", 4);
        const uint32 Width = uint32(W), Ht = uint32(H), SID = uint32(Session);
        const uint64 ID = uint64(Seq);
        FMemory::Memcpy(Bytes.GetData()+4, &Width, 4);
        FMemory::Memcpy(Bytes.GetData()+8, &Ht, 4);
        FMemory::Memcpy(Bytes.GetData()+12, &SID, 4);
        FMemory::Memcpy(Bytes.GetData()+16, &ID, 8);
        for (int32 I = 0; I < Pixels.Num(); ++I)
        {
            const FColor Color = Pixels[I].ToFColor(true);
            Bytes[24+4*I] = Color.R;
            Bytes[25+4*I] = Color.G;
            Bytes[26+4*I] = Color.B;
            Bytes[27+4*I] = uint8(FMath::Clamp(FMath::RoundToInt((1.0f-Pixels[I].A)*255), 0, 255));
        }
        const FString Temp = Output + TEXT(".tmp");
        if (FFileHelper::SaveArrayToFile(Bytes, *Temp))
            IFileManager::Get().Move(*Output, *Temp, true, true);
        if (++RenderCount == 1 || RenderCount % 300 == 0)
            UE_LOG(LogPimientoBridge, Display, TEXT("Rendered frame %llu: %dx%d, %d plants, height %.3fm"), ID, int32(W), int32(H), Bases->Num(), Height);
        return true;
    }

public:
    virtual void StartupModule() override
    {
        if (!FParse::Param(FCommandLine::Get(), TEXT("PimientoBridge"))) return;
        int32 Port = 5006;
        FParse::Value(FCommandLine::Get(), TEXT("PimientoPort="), Port);
        Output = TEXT("/tmp/pimiento_unreal/render.rgba");
        FParse::Value(FCommandLine::Get(), TEXT("PimientoOutput="), Output);
        IFileManager::Get().MakeDirectory(*FPaths::GetPath(Output), true);
        Socket = FUdpSocketBuilder(TEXT("PimientoUnrealBridge"))
            .AsNonBlocking().BoundToAddress(FIPv4Address(127,0,0,1)).BoundToPort(Port)
            .WithReceiveBufferSize(2*1024*1024);
        if (!Socket) { UE_LOG(LogPimientoBridge, Error, TEXT("Cannot bind localhost UDP %d"), Port); return; }
        Ticker = FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateRaw(this, &FPimientoARModule::Tick));
        UE_LOG(LogPimientoBridge, Display, TEXT("Listening on localhost:%d; render output: %s"), Port, *Output);
    }
    virtual void ShutdownModule() override
    {
        if (Ticker.IsValid()) FTSTicker::GetCoreTicker().RemoveTicker(Ticker);
        if (Socket) { Socket->Close(); ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM)->DestroySocket(Socket); }
        for (auto& Plant : Plants) if (Plant.IsValid()) Plant->Destroy();
        if (Capture.IsValid()) Capture->Destroy();
    }
};

IMPLEMENT_MODULE(FPimientoARModule, PimientoAR)
