// Copyright Epic Games, Inc. All Rights Reserved.

#include "NanoGS.h"
#include "GaussianSplatViewExtension.h"
#include "GaussianSplatRenderer.h"
#include "GaussianSplatSceneProxy.h"
#include "GaussianGlobalAccumulator.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "ShaderCore.h"
#include "SceneViewExtension.h"
#include "Misc/CoreDelegates.h"
#include "Engine/Engine.h"
#include "RenderUtils.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "SceneView.h"
#include "SceneRendering.h"
#include "ScreenPass.h"

#define LOCTEXT_NAMESPACE "FNanoGSModule"

// Pass 2 parameter struct: declares IntermediateTexture as an RDG-tracked shader resource
// so that RDG inserts the proper RTV→SRV barrier between Pass 1 (write) and Pass 2 (read).
BEGIN_SHADER_PARAMETER_STRUCT(FGaussianCompositePassParameters, )
	SHADER_PARAMETER_RDG_TEXTURE(Texture2D, IntermediateTexture)
	RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

//----------------------------------------------------------------------
// Console Variables for Gaussian Splatting
//----------------------------------------------------------------------

/** Show cluster debug visualization (Nanite-style coloring) */
TAutoConsoleVariable<int32> CVarShowClusterBounds(
	TEXT("gs.ShowClusterBounds"),
	0,
	TEXT("Debug visualization for Gaussian Splat clusters (Nanite-style).\n")
	TEXT("When enabled, shows cluster colors on black background (like Nanite debug view).\n")
	TEXT(" 0: Off (default)\n")
	TEXT(" 1: Show cluster colors (each cluster gets a unique random color)"),
	ECVF_RenderThreadSafe);

/** Maximum number of splats the global accumulator will allocate working buffers for.
 *  Caps VRAM usage for ViewData/sort/histogram buffers. If total visible splats exceed
 *  this budget (after Nanite LOD compaction), excess splats are simply not rendered.
 *  When budget is active, closer assets get priority (farther assets culled first).
 *  Default: 0 (unlimited). Example: 3M budget uses ~195 MB working buffers. */
TAutoConsoleVariable<int32> CVarMaxRenderBudget(
	TEXT("gs.MaxRenderBudget"),
	0,
	TEXT("Maximum number of splats to render per frame (render budget).\n")
	TEXT("Caps global accumulator buffer allocation and GPU-side visible count.\n")
	TEXT("When budget is exceeded, farther assets are culled first (closer assets have priority).\n")
	TEXT("Default: 0 (unlimited). Set to a positive value (e.g. 3000000) to limit splat count."),
	ECVF_RenderThreadSafe);

/** Debug: Force a specific LOD level for debugging LOD hierarchy */
TAutoConsoleVariable<int32> CVarDebugForceLODLevel(
	TEXT("gs.DebugForceLODLevel"),
	-1,
	TEXT("Force rendering of a specific LOD level for debugging (only affects Nanite-enabled assets).\n")
	TEXT("This ignores normal LOD selection and forces all clusters to use specified level.\n")
	TEXT(" -1: Auto - normal LOD selection based on distance/error (default)\n")
	TEXT("  0: Force leaf clusters only - render original splats (finest detail)\n")
	TEXT("  1+: Force specific LOD level (1 = first parent level, 2 = second, etc.)\n")
	TEXT("Note: Higher levels have fewer, coarser splats. Max level depends on asset size.\n")
	TEXT("Use with gs.ShowClusterBounds 2 to visualize which LOD level is being rendered."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarMobileXRCullUnion(
	TEXT("gs.MobileXRCullUnion"),
	0,
	TEXT("Coarse frustum culling for Mobile LDR Multi-View.\n")
	TEXT(" 0: Cull objects and clusters against the eye being rendered.\n")
	TEXT(" 1: Keep objects and clusters when either eye intersects their bounds."),
	ECVF_RenderThreadSafe);

// Export for other modules
int32 GGaussianSplatShowClusterBounds = 0;

// Helper to get the renderer module
static IRendererModule& GetRendererModuleRef()
{
	return FModuleManager::GetModuleChecked<IRendererModule>("Renderer");
}

void FNanoGSModule::StartupModule()
{
	// Register the shader directory so we can use our custom shaders
	FString PluginShaderDir = FPaths::Combine(IPluginManager::Get().FindPlugin(TEXT("NanoGS"))->GetBaseDir(), TEXT("Shaders"));
	AddShaderSourceDirectoryMapping(TEXT("/Plugin/NanoGS"), PluginShaderDir);

	// Allocate the global accumulator (buffers are created lazily on first render)
	GlobalAccumulator = MakeUnique<FGaussianGlobalAccumulator>();

	// Register post-opaque render delegate for rendering
	PostOpaqueRenderDelegateHandle = GetRendererModuleRef().RegisterPostOpaqueRenderDelegate(
		FPostOpaqueRenderDelegate::CreateRaw(this, &FNanoGSModule::OnPostOpaqueRender_RenderThread));

	// Defer view extension creation until GEngine is valid
	// (StartupModule runs before GEngine is initialized, causing an ensure failure)
	PostEngineInitDelegateHandle = FCoreDelegates::OnPostEngineInit.AddRaw(this, &FNanoGSModule::OnPostEngineInit);

	UE_LOG(LogTemp, Log, TEXT("GaussianSplatting module started. Shader directory: %s"), *PluginShaderDir);
}

void FNanoGSModule::OnPostEngineInit()
{
	// Skip view extension creation during cooking/commandlet — GEngine is null in those contexts
	if (IsRunningCommandlet() || !GEngine)
	{
		UE_LOG(LogTemp, Log, TEXT("GaussianSplatting: Skipping ViewExtension creation (commandlet/cook mode)"));
		return;
	}

	// Now GEngine is valid — safe to create the view extension
	ViewExtension = FSceneViewExtensions::NewExtension<FGaussianSplatViewExtension>();

	if (!ViewExtension.IsValid())
	{
		UE_LOG(LogTemp, Error, TEXT("GaussianSplatting: Failed to create ViewExtension!"));
	}
	else
	{
		UE_LOG(LogTemp, Log, TEXT("GaussianSplatting: ViewExtension created successfully (deferred init)"));
	}
}

static bool UsesMobileLDROutput(const FSceneView& View)
{
	return IsMobilePlatform(View.GetShaderPlatform()) && !IsMobileHDR()
		&& View.Family && View.Family->bResolveScene
		&& !View.bIsSceneCapture && !View.bIsReflectionCapture && !View.bIsPlanarReflection;
}

void FNanoGSModule::OnPostOpaqueRender_RenderThread(FPostOpaqueRenderParameters& Parameters)
{
	if (Parameters.View && !UsesMobileLDROutput(*Parameters.View))
	{
		RenderSplats_RenderThread(Parameters, false);
	}
}

void FNanoGSModule::OnPostRenderView_RenderThread(FRDGBuilder& GraphBuilder, const FSceneView& View)
{
	if (!View.bIsViewInfo || !UsesMobileLDROutput(View) || !View.Family->RenderTarget)
	{
		return;
	}

	// Mobile Forward can resolve MSAA directly to the XR swapchain. At this point
	// the view-family output is ready, irrespective of how the renderer reached it.
	FRDGTextureRef Output = TryCreateViewFamilyTexture(GraphBuilder, *View.Family);
	if (!Output)
	{
		return;
	}

	const FViewInfo& ViewInfo = static_cast<const FViewInfo&>(View);
	FPostOpaqueRenderParameters Parameters;
	Parameters.GraphBuilder = &GraphBuilder;
	Parameters.View = &ViewInfo;
	Parameters.ColorTexture = Output;
	Parameters.ViewportRect = ViewInfo.ViewRect;
	RenderSplats_RenderThread(Parameters, true);
}

void FNanoGSModule::RenderSplats_RenderThread(FPostOpaqueRenderParameters& Parameters, bool bCompositeToViewFamily)
{
	FGaussianSplatViewExtension* Ext = FGaussianSplatViewExtension::Get();
	if (!Ext || !Parameters.GraphBuilder || !Parameters.View)
	{
		return;
	}

	FRDGBuilder& GraphBuilder = *Parameters.GraphBuilder;
	const FSceneView* SceneView = Parameters.View;

	TArray<FGaussianSplatSceneProxy*> Proxies;
	Ext->GetRegisteredProxies(Proxies);

	if (Proxies.Num() == 0)
	{
		return;
	}

	// Sort proxies back-to-front for correct depth ordering
	if (Proxies.Num() > 1)
	{
		FVector CameraPosition = SceneView->ViewMatrices.GetViewOrigin();
		Proxies.Sort([CameraPosition](const FGaussianSplatSceneProxy& A, const FGaussianSplatSceneProxy& B)
		{
			float DistA = FVector::DistSquared(CameraPosition, A.GetBounds().Origin);
			float DistB = FVector::DistSquared(CameraPosition, B.GetBounds().Origin);
			return DistA > DistB;
		});
	}

	FRDGTexture* ColorTexture = Parameters.ColorTexture;
	FRDGTexture* DepthTexture = Parameters.DepthTexture;
	FRDGTexture* VelocityTexture = Parameters.VelocityTexture;
	if (!ColorTexture)
	{
		return;
	}

	const FViewInfo& ViewInfo = *Parameters.View;
	const FIntRect SplatRect = FGaussianSplatRenderer::GetSplatRenderRect(ViewInfo);
	FIntRect OutputRect = SplatRect;
	if (bCompositeToViewFamily)
	{
		// Match the rectangle submitted to OpenXR, including its swapchain offset.
		OutputRect = ViewInfo.PrimaryScreenPercentageMethod == EPrimaryScreenPercentageMethod::RawOutput
			? ViewInfo.ViewRect : ViewInfo.UnscaledViewRect;

		if (SplatRect.IsEmpty() || OutputRect.IsEmpty() || OutputRect.Min.X < 0 || OutputRect.Min.Y < 0
			|| OutputRect.Max.X > ColorTexture->Desc.Extent.X || OutputRect.Max.Y > ColorTexture->Desc.Extent.Y)
		{
			return;
		}
	}

	int32 DebugMode = CVarShowClusterBounds.GetValueOnRenderThread();

	// Mobile Multi-View uses array layers for the eye targets. Each view callback
	// composites only into the layer associated with that eye.
	int32 ViewIndex = 0;
	if (SceneView->Family)
	{
		const int32 FoundIndex = SceneView->Family->Views.Find(SceneView);
		ViewIndex = FoundIndex != INDEX_NONE ? FoundIndex : FMath::Max(SceneView->StereoViewIndex, 0);
	}
	const bool bLayeredSceneColor = ColorTexture->Desc.ArraySize > 1;
	const int32 OutputSlice = bCompositeToViewFamily && SceneView->StereoViewIndex >= 0
		? SceneView->StereoViewIndex : ViewIndex;
	if (bLayeredSceneColor && OutputSlice >= ColorTexture->Desc.ArraySize)
	{
		return;
	}
	const int16 SceneColorSlice = bLayeredSceneColor ? static_cast<int16>(OutputSlice) : -1;

	const bool bMobileXRMultiView = bCompositeToViewFamily && bLayeredSceneColor && ViewInfo.bIsMobileMultiViewEnabled;
	const FSceneView* OtherEye = nullptr;
	if (bMobileXRMultiView && CVarMobileXRCullUnion.GetValueOnRenderThread() != 0)
	{
		const FSceneView* PrimaryEye = SceneView->GetPrimarySceneView();
		const FSceneView* SecondaryEye = PrimaryEye->GetInstancedSceneView();
		if (SecondaryEye)
		{
			if (SceneView == PrimaryEye)
			{
				OtherEye = SecondaryEye;
			}
			else if (SceneView == SecondaryEye)
			{
				OtherEye = PrimaryEye;
			}
		}
	}

	// Create intermediate render target for sRGB-space alpha blending.
	// Gaussian splatting trains in sRGB space, so blending must happen in sRGB space
	// to produce correct colors. After compositing, we convert sRGB→linear for SceneColor.
	// This RT is private to one eye, so it never needs to be layered.
	FRDGTextureDesc IntermediateDesc = FRDGTextureDesc::Create2D(
		bCompositeToViewFamily ? SplatRect.Max : ColorTexture->Desc.Extent,
		// Use the blendable mobile Vulkan format validated on-device. Retain
		// the original floating-point accumulation on other shader platforms.
		IsVulkanMobilePlatform(ViewInfo.GetShaderPlatform()) ? PF_B8G8R8A8 : PF_FloatRGBA,
		FClearValueBinding(FLinearColor::Transparent),
		TexCreate_RenderTargetable | TexCreate_ShaderResource);
	FRDGTexture* IntermediateTexture = GraphBuilder.CreateTexture(IntermediateDesc, TEXT("GaussianSplatIntermediateRT"));

	// Pass 1: Render splats to intermediate RT (sRGB blending)
	FRenderTargetParameters* Pass1Parameters = GraphBuilder.AllocParameters<FRenderTargetParameters>();
	Pass1Parameters->RenderTargets[0] = FRenderTargetBinding(IntermediateTexture, ERenderTargetLoadAction::EClear);
	// Bind velocity texture for TAA/TSR motion vector output
	if (VelocityTexture)
	{
		const int16 VelocitySlice = VelocityTexture->Desc.ArraySize > 1 ? SceneColorSlice : -1;
		Pass1Parameters->RenderTargets[1] = FRenderTargetBinding(VelocityTexture, ERenderTargetLoadAction::ELoad, 0, VelocitySlice);
	}
	// FDepthStencilBinding cannot select a layer of the depth target for this
	// single-eye pass. Keep the depth/stencil attachment for unlayered views.
	if (DepthTexture && !bLayeredSceneColor)
	{
		// Enable depth writes so TSR/TAA can properly detect disocclusion
		// Splats will write their center depth for each rendered pixel
		Pass1Parameters->RenderTargets.DepthStencil = FDepthStencilBinding(
			DepthTexture,
			ERenderTargetLoadAction::ELoad,
			ERenderTargetLoadAction::ELoad,
			FExclusiveDepthStencil::DepthWrite_StencilWrite
		);
	}

	if (!GlobalAccumulator.IsValid())
	{
		return;
	}

	//------------------------------------------------------------------
	// GLOBAL ACCUMULATOR PATH: Phase 1 (per-proxy CalcViewData) +
	// Phase 2 (single CalcDistances + RadixSort) + single DrawSplats
	//------------------------------------------------------------------

		// Build the list of visible proxies and compute total splat count (CPU-side)
		struct FProxyRenderInfo
		{
			FGaussianSplatSceneProxy* Proxy;
			FMatrix LocalToWorld;
			uint32 GlobalBaseOffset;
			bool bUseLODRendering;
			float DistanceToCamera;  // For budget priority sorting (closer = higher priority)
		};
		TArray<FProxyRenderInfo> VisibleProxies;
		uint32 TotalSplatCount = 0;

		const FVector CameraLocation = OtherEye
			? (SceneView->ViewMatrices.GetViewOrigin() + OtherEye->ViewMatrices.GetViewOrigin()) * 0.5
			: SceneView->ViewLocation;

		for (FGaussianSplatSceneProxy* Proxy : Proxies)
		{
			if (!Proxy) continue;
			if (&Proxy->GetScene() != SceneView->Family->Scene) continue;
			if (!Proxy->IsShown(SceneView)) continue;

			const FBoxSphereBounds& Bounds = Proxy->GetBounds();
			// Also accept the other eye's frustum when stereo-union culling is enabled.
			if (!SceneView->ViewFrustum.IntersectBox(Bounds.Origin, Bounds.BoxExtent)
				&& (!OtherEye || !OtherEye->ViewFrustum.IntersectBox(Bounds.Origin, Bounds.BoxExtent)))
			{
				continue;
			}

			FGaussianSplatGPUResources* GPUResources = Proxy->GetGPUResources();
			if (!GPUResources || !GPUResources->IsValid()) continue;

			FProxyRenderInfo Info;
			Info.Proxy = Proxy;
			Info.LocalToWorld = Proxy->GetLocalToWorld();
			Info.GlobalBaseOffset = 0;  // Will be computed after sorting
			Info.bUseLODRendering = GPUResources->bEnableNanite && GPUResources->bHasLODSplats;
			Info.DistanceToCamera = FVector::Dist(Bounds.Origin, CameraLocation);
			VisibleProxies.Add(Info);
		}

		// Sort by distance: closer proxies first (get budget priority when MaxRenderBudget is active)
		VisibleProxies.Sort([](const FProxyRenderInfo& A, const FProxyRenderInfo& B)
		{
			return A.DistanceToCamera < B.DistanceToCamera;
		});

		// Compute GlobalBaseOffset and TotalSplatCount after sorting
		for (FProxyRenderInfo& Info : VisibleProxies)
		{
			Info.GlobalBaseOffset = TotalSplatCount;
			TotalSplatCount += (uint32)Info.Proxy->GetSplatCount();
		}

		if (TotalSplatCount == 0)
		{
			return;
		}

		// Match the unjittered projection used to build the splat view data.
		const FMatrix CurrentVP = SceneView->ViewMatrices.GetViewMatrix() * SceneView->ViewMatrices.GetProjectionNoAAMatrix();
		const FMatrix OtherEyeVP = OtherEye ? OtherEye->ViewMatrices.GetViewProjectionMatrix() : FMatrix::Identity;
		const int32 CurrentDebugForceLODLevel = CVarDebugForceLODLevel.GetValueOnRenderThread();

		FGaussianGlobalAccumulator* RawAccumulator = GlobalAccumulator.Get();

		// Read render budget for global accumulator buffer cap.
		// Disable budget when forcing LOD level — the debug command needs to show
		// all assets regardless of splat count (user expects to see quality vs performance).
		int32 BudgetVal = CVarMaxRenderBudget.GetValueOnRenderThread();
		uint32 MaxRenderBudget = (BudgetVal > 0) ? (uint32)BudgetVal : 0;
		if (CurrentDebugForceLODLevel >= 0)
		{
			MaxRenderBudget = 0;  // Unlimited — debug mode overrides budget
		}

		struct FGaussianDrawState
		{
			FBufferRHIRef IndexBuffer;
			uint32 SplatCount = 0;
			bool bIndirect = false;
		};
		FGaussianDrawState* DrawState = GraphBuilder.AllocObject<FGaussianDrawState>();

		FRDGPassRef ComputePass = GraphBuilder.AddPass(
			RDG_EVENT_NAME("GaussianSplat_PrepareViewData"),
			// The accumulator owns its RHI buffers and manages their transitions.
			ERDGPassFlags::None | ERDGPassFlags::NeverParallel,
			[SceneView, OtherEye, VisibleProxies, TotalSplatCount, RawAccumulator,
			 DrawState, CurrentVP, OtherEyeVP, ViewSize = SplatRect.Size(),
			 CurrentDebugForceLODLevel, DebugMode, MaxRenderBudget](FRHICommandListImmediate& RHICmdList)
			{
				if (!SceneView) return;
				SCOPED_DRAW_EVENT(RHICmdList, GaussianSplatPrepareViewData);

				// SAFETY CHECK: Re-validate all proxies before rendering.
				// Proxies may have been destroyed between when we built VisibleProxies
				// and when this lambda executes (RDG deferred execution).
				// We need to rebuild the list with only valid proxies.
				TArray<FProxyRenderInfo> ValidProxies;
				ValidProxies.Reserve(VisibleProxies.Num());
				uint32 NewTotalSplatCount = 0;

				for (const auto& Info : VisibleProxies)
				{
					// Check if proxy is still valid (not destroyed or pending destruction)
					if (Info.Proxy && Info.Proxy->IsValidForRendering())
					{
						FProxyRenderInfo ValidInfo = Info;
						ValidInfo.GlobalBaseOffset = NewTotalSplatCount;
						NewTotalSplatCount += (uint32)Info.Proxy->GetSplatCount();
						ValidProxies.Add(ValidInfo);
					}
				}

				// If no valid proxies remain, skip rendering entirely
				if (ValidProxies.Num() == 0 || NewTotalSplatCount == 0)
				{
					return;
				}

				DrawState->IndexBuffer = ValidProxies[0].Proxy->GetGPUResources()->IndexBuffer;

				// Invalidate cache skip if the proxy list changed (some proxies were destroyed)
				// This ensures we don't use stale cached data when the scene has changed
				if (ValidProxies.Num() != VisibleProxies.Num() || NewTotalSplatCount != TotalSplatCount)
				{
					RawAccumulator->bHasCachedSortData = false;
				}

				// Initialize color textures (deferred init) - only for valid proxies
				for (const auto& Info : ValidProxies)
				{
					Info.Proxy->TryInitializeColorTexture(RHICmdList);
				}

				// Ensure global buffers are large enough for all splats
				RawAccumulator->ResizeIfNeeded(RHICmdList, NewTotalSplatCount);

				// Another eye may have updated these shared buffers since this pass was queued.
				bool bCanReuseSort = RawAccumulator->bHasCachedSortData
					&& RawAccumulator->CachedStereoViewIndex == SceneView->StereoViewIndex
					&& RawAccumulator->CachedViewSize == ViewSize
					&& RawAccumulator->CachedTotalSplatCount == NewTotalSplatCount
					&& RawAccumulator->CachedOtherEyeViewProjectionMatrix.Equals(OtherEyeVP, 0.0)
					&& RawAccumulator->CachedViewProjectionMatrix.Equals(CurrentVP, 0.0);
				if (bCanReuseSort)
				{
					for (const FProxyRenderInfo& Info : ValidProxies)
					{
						const FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
						const float ErrorThreshold = FMath::Max(0.1f, Info.Proxy->GetLODErrorThreshold());
						if (!GPUResources || !GPUResources->bHasCachedSortData
							|| !GPUResources->CachedViewProjectionMatrix.Equals(RawAccumulator->CachedViewProjectionMatrix, 0.0)
							|| !GPUResources->CachedLocalToWorld.Equals(Info.LocalToWorld, 0.0)
							|| GPUResources->CachedOpacityScale != Info.Proxy->GetOpacityScale()
							|| GPUResources->CachedSplatScale != Info.Proxy->GetSplatScale()
							|| GPUResources->CachedErrorThreshold != ErrorThreshold
							|| GPUResources->CachedDebugMode != DebugMode
							|| GPUResources->CachedDebugForceLODLevel != CurrentDebugForceLODLevel)
						{
							bCanReuseSort = false;
							break;
						}
					}
				}

				// Re-check if all valid proxies support Nanite compaction
				bool bAllValidNanite = true;
				for (const auto& Info : ValidProxies)
				{
					FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
					if (!GPUResources || !GPUResources->bEnableNanite || !GPUResources->bHasClusterData || !GPUResources->bSupportsCompaction)
					{
						bAllValidNanite = false;
						break;
					}
				}

				// Cap to MAX_PROXY_COUNT
				if ((uint32)ValidProxies.Num() > FGaussianGlobalAccumulator::MAX_PROXY_COUNT)
				{
					bAllValidNanite = false;
				}

				if (bAllValidNanite)
				{
					//==================================================
					// GLOBAL + COMPACTION PATH
					// All proxies are Nanite-enabled: GPU compaction
					// reduces working set from TotalSplatCount → TotalVisible
					// (~140x reduction at LOD5 for a 719K-splat tile).
					//==================================================

					// Ensure fixed-size prefix-sum buffers exist (allocated once)
					RawAccumulator->EnsureCompactionBuffersAllocated(RHICmdList);

					if (!bCanReuseSort)
					{
						// --------------------------------------------------
						// Phase 0: Per-proxy culling + compaction + indirect args
						// Early-out: skip proxies once cumulative splat count
						// exceeds MaxRenderBudget (CPU-side estimate using total
						// splat count as conservative upper bound for visible count).
						// Proxies are sorted by distance, so closer ones get priority.
						// --------------------------------------------------
						int32 NumProcessedProxies = 0;
						uint32 CumulativeSplatCount = 0;

						for (const auto& Info : ValidProxies)
						{
							// Budget early-out: if cumulative total already exceeds budget,
							// skip culling/compaction for remaining (farther) proxies
							if (MaxRenderBudget > 0 && CumulativeSplatCount >= MaxRenderBudget)
							{
								break;
							}

							FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
							if (!GPUResources) continue;  // Extra safety check
							int32 SplatCount = Info.Proxy->GetSplatCount();
							int32 OriginalSplatCount = SplatCount - GPUResources->LODSplatCount;

							// Cluster culling → fills ClusterVisibilityBitmap
							FGaussianSplatRenderer::DispatchClusterCulling(
								RHICmdList, *SceneView, GPUResources,
								Info.LocalToWorld, Info.Proxy->GetLODErrorThreshold(), Info.bUseLODRendering, OtherEye);

							// Compact → fills CompactedSplatIndices + VisibleSplatCountBuffer
							FGaussianSplatRenderer::DispatchCompactSplats(
								RHICmdList, GPUResources,
								SplatCount, OriginalSplatCount, Info.bUseLODRendering);

							// PrepareIndirectArgs → fills IndirectDispatchArgsBuffer for CalcViewData
							FGaussianSplatRenderer::DispatchPrepareIndirectArgs(RHICmdList, GPUResources);

							CumulativeSplatCount += (uint32)SplatCount;
							NumProcessedProxies++;
						}

						// --------------------------------------------------
						// Phase 1: Gather visible counts + GPU prefix sum
						// Only gather from proxies that were actually processed
						// --------------------------------------------------
						for (int32 i = 0; i < NumProcessedProxies; i++)
						{
							FGaussianSplatGPUResources* GPUResources = ValidProxies[i].Proxy->GetGPUResources();
							if (!GPUResources) continue;  // Extra safety check
							FGaussianSplatRenderer::DispatchGatherVisibleCount(
								RHICmdList, GPUResources, RawAccumulator, i);
						}

						// Single 1-thread dispatch: computes prefix sums + writes all indirect args
						FGaussianSplatRenderer::DispatchPrefixSumVisibleCounts(
							RHICmdList, RawAccumulator, NumProcessedProxies, MaxRenderBudget);

						// --------------------------------------------------
						// Phase 2: Per-proxy CalcViewData → global buffer
						// (indirect dispatch, only visible splats per proxy)
						// Only process proxies that went through culling/compaction
						// --------------------------------------------------
						for (int32 i = 0; i < NumProcessedProxies; i++)
						{
							const auto& Info = ValidProxies[i];
							FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
							if (!GPUResources) continue;  // Extra safety check
							int32 SplatCount = Info.Proxy->GetSplatCount();
							int32 OriginalSplatCount = SplatCount - GPUResources->LODSplatCount;

							FGaussianSplatRenderer::DispatchCalcViewDataCompactedGlobal(
								RHICmdList, *SceneView, GPUResources,
								Info.LocalToWorld,
								SplatCount,
								OriginalSplatCount,
								Info.Proxy->GetSHOrder(),
								Info.Proxy->GetOpacityScale(),
								Info.Proxy->GetSplatScale(),
								i,
								RawAccumulator,
								MaxRenderBudget);
						}

						// --------------------------------------------------
						// Phase 3: Single global CalcDistances + RadixSort
						// (all indirect — count driven by GPU prefix sum)
						// --------------------------------------------------
						FGaussianSplatRenderer::DispatchCalcDistancesGlobalIndirect(RHICmdList, RawAccumulator);
						FGaussianSplatRenderer::DispatchRadixSortGlobalIndirect(RHICmdList, RawAccumulator);

						// Update caches — only for processed proxies
						RawAccumulator->bHasCachedSortData = true;
						RawAccumulator->CachedTotalSplatCount = NewTotalSplatCount;
						RawAccumulator->CachedViewProjectionMatrix = CurrentVP;
						RawAccumulator->CachedOtherEyeViewProjectionMatrix = OtherEyeVP;
						RawAccumulator->CachedStereoViewIndex = SceneView->StereoViewIndex;
						RawAccumulator->CachedViewSize = ViewSize;

						for (int32 i = 0; i < ValidProxies.Num(); i++)
						{
							FGaussianSplatGPUResources* GPUResources = ValidProxies[i].Proxy->GetGPUResources();
							if (!GPUResources) continue;

							if (i < NumProcessedProxies)
							{
								const auto& Info = ValidProxies[i];
								GPUResources->CachedViewProjectionMatrix = CurrentVP;
								GPUResources->CachedLocalToWorld = Info.LocalToWorld;
								GPUResources->CachedOpacityScale = Info.Proxy->GetOpacityScale();
								GPUResources->CachedSplatScale = Info.Proxy->GetSplatScale();
								GPUResources->CachedErrorThreshold = FMath::Max(0.1f, Info.Proxy->GetLODErrorThreshold());
								GPUResources->CachedDebugMode = DebugMode;
								GPUResources->CachedDebugForceLODLevel = CurrentDebugForceLODLevel;
								GPUResources->bHasCachedSortData = true;
							}
							else
							{
								// Invalidate cache for budget-skipped proxies so they
								// don't block the camera-static skip check
								GPUResources->bHasCachedSortData = false;
							}
						}
					}

					DrawState->bIndirect = true;
					DrawState->SplatCount = NewTotalSplatCount;
				}
				else
				{
					//==================================================
					// NON-COMPACTION GLOBAL PATH (fallback)
					// Not all proxies are Nanite-enabled.
					// Sorts all NewTotalSplatCount splats (no compaction benefit).
					// Still provides correct cross-tile alpha blending.
					//==================================================

					// Cap splat count to render budget (CPU-side enforcement)
					uint32 CappedTotalSplatCount = NewTotalSplatCount;
					if (MaxRenderBudget > 0 && CappedTotalSplatCount > MaxRenderBudget)
					{
						CappedTotalSplatCount = MaxRenderBudget;
					}

					if (!bCanReuseSort)
					{
						// --------------------------------------------------
						// Phase 1: Per-proxy ClusterCulling + CalcViewData
						// --------------------------------------------------
						for (const auto& Info : ValidProxies)
						{
							// Skip proxies that would write beyond the render budget
							if (MaxRenderBudget > 0 && Info.GlobalBaseOffset >= MaxRenderBudget)
							{
								break;  // All subsequent proxies also exceed the budget
							}

							FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
							if (!GPUResources) continue;  // Extra safety check

							// Cluster culling for Nanite-enabled proxies
							if (GPUResources->bEnableNanite && GPUResources->bHasClusterData)
							{
								FGaussianSplatRenderer::DispatchClusterCulling(
									RHICmdList, *SceneView, GPUResources,
									Info.LocalToWorld, Info.Proxy->GetLODErrorThreshold(), Info.bUseLODRendering, OtherEye);
							}

							// CalcViewData → writes to GlobalViewDataBuffer at GlobalBaseOffset
							FGaussianSplatRenderer::DispatchCalcViewDataGlobal(
								RHICmdList, *SceneView, GPUResources,
								Info.LocalToWorld,
								Info.Proxy->GetSplatCount(),
								Info.Proxy->GetSHOrder(),
								Info.Proxy->GetOpacityScale(),
								Info.Proxy->GetSplatScale(),
								Info.bUseLODRendering,
								Info.GlobalBaseOffset,
								RawAccumulator);
						}

						// --------------------------------------------------
						// Phase 2: Single global CalcDistances + RadixSort
						// --------------------------------------------------
						FGaussianSplatRenderer::DispatchCalcDistancesGlobal(RHICmdList, RawAccumulator, (int32)CappedTotalSplatCount);
						FGaussianSplatRenderer::DispatchRadixSortGlobal(RHICmdList, RawAccumulator, (int32)CappedTotalSplatCount);

						// Update caches
						RawAccumulator->bHasCachedSortData = true;
						RawAccumulator->CachedTotalSplatCount = NewTotalSplatCount;
						RawAccumulator->CachedViewProjectionMatrix = CurrentVP;
						RawAccumulator->CachedOtherEyeViewProjectionMatrix = OtherEyeVP;
						RawAccumulator->CachedStereoViewIndex = SceneView->StereoViewIndex;
						RawAccumulator->CachedViewSize = ViewSize;

						for (const auto& Info : ValidProxies)
						{
							FGaussianSplatGPUResources* GPUResources = Info.Proxy->GetGPUResources();
							if (!GPUResources) continue;  // Extra safety check
							GPUResources->CachedViewProjectionMatrix = CurrentVP;
							GPUResources->CachedLocalToWorld = Info.LocalToWorld;
							GPUResources->CachedOpacityScale = Info.Proxy->GetOpacityScale();
							GPUResources->CachedSplatScale = Info.Proxy->GetSplatScale();

							GPUResources->CachedErrorThreshold = FMath::Max(0.1f, Info.Proxy->GetLODErrorThreshold());
							GPUResources->CachedDebugMode = DebugMode;
							GPUResources->CachedDebugForceLODLevel = CurrentDebugForceLODLevel;
							GPUResources->bHasCachedSortData = true;
						}
					}

					DrawState->SplatCount = CappedTotalSplatCount;
				}

				if (!bCanReuseSort)
				{
					RHICmdList.Transition(FRHITransitionInfo(
						RawAccumulator->GlobalViewDataBuffer, ERHIAccess::SRVCompute, ERHIAccess::SRVGraphics));
				}
			}
		);

		// Record both passes serially on the graphics queue so the next eye can reuse
		// the working buffers only after this eye has recorded its draw.
		FRDGPassRef DrawPass = GraphBuilder.AddPass(
			RDG_EVENT_NAME("GaussianSplat_RenderToIntermediate"),
			Pass1Parameters,
			ERDGPassFlags::Raster | ERDGPassFlags::NeverCull | ERDGPassFlags::NeverParallel,
			[SceneView, RawAccumulator, DrawState, DebugMode](FRHICommandListImmediate& RHICmdList)
			{
				if (DrawState->SplatCount == 0)
				{
					return;
				}

				if (DrawState->bIndirect)
				{
					FGaussianSplatRenderer::DrawSplatsGlobalIndirect(
						RHICmdList, *SceneView, RawAccumulator, DrawState->IndexBuffer, DebugMode);
				}
				else
				{
					FGaussianSplatRenderer::DrawSplatsGlobal(
						RHICmdList, *SceneView, RawAccumulator,
						DrawState->IndexBuffer, static_cast<int32>(DrawState->SplatCount), DebugMode);
				}
			}
		);
		GraphBuilder.AddPassDependency(ComputePass, DrawPass);

		// Pass 2: Composite splats using the destination's color encoding.
		// Use FGaussianCompositePassParameters to declare IntermediateTexture as an RDG-tracked
		// shader resource input. This ensures RDG inserts the required RTV→SRV resource barrier
		// between Pass 1 (which writes IntermediateTexture as a render target) and this pass
		// (which reads it as a shader resource). Without this, the GPU may read stale/partial
		// data from IntermediateTexture, producing rectangular block artifacts.
		ERenderTargetLoadAction CompositeColorLoadAction = (DebugMode > 0) ? ERenderTargetLoadAction::EClear : ERenderTargetLoadAction::ELoad;
		FGaussianCompositePassParameters* Pass2Parameters = GraphBuilder.AllocParameters<FGaussianCompositePassParameters>();
		Pass2Parameters->IntermediateTexture = IntermediateTexture;
		Pass2Parameters->RenderTargets[0] = FRenderTargetBinding(ColorTexture, CompositeColorLoadAction, 0, SceneColorSlice);

		const bool bOutputSRGB = EnumHasAnyFlags(ColorTexture->Desc.Flags, TexCreate_SRGB);
		GraphBuilder.AddPass(
			RDG_EVENT_NAME("GaussianSplat_Composite"),
			Pass2Parameters,
			// NeverMerge: the other eye's composite is the immediately following pass and
			// writes the same texture at a different array slice. RDG keys render targets by
			// texture pointer only, so merging them would produce an invalid framebuffer.
			ERDGPassFlags::Raster | ERDGPassFlags::NeverMerge | ERDGPassFlags::NeverCull,
			[IntermediateTexture, SplatRect, OutputRect, bCompositeToViewFamily, bOutputSRGB](FRHICommandListImmediate& RHICmdList)
			{
				FRHITexture* IntermediateRHI = IntermediateTexture->GetRHI();
				if (!IntermediateRHI) return;

				FGaussianSplatRenderer::CompositeToSceneColor(
					RHICmdList, IntermediateRHI, SplatRect, OutputRect, bCompositeToViewFamily, bOutputSRGB);
			}
		);
}

void FNanoGSModule::ShutdownModule()
{
	// Remove deferred init delegate
	if (PostEngineInitDelegateHandle.IsValid())
	{
		FCoreDelegates::OnPostEngineInit.Remove(PostEngineInitDelegateHandle);
		PostEngineInitDelegateHandle.Reset();
	}

	// Unregister post-opaque render delegate
	if (PostOpaqueRenderDelegateHandle.IsValid())
	{
		GetRendererModuleRef().RemovePostOpaqueRenderDelegate(PostOpaqueRenderDelegateHandle);
		PostOpaqueRenderDelegateHandle.Reset();
	}

	// Release global accumulator GPU buffers from the render thread
	if (GlobalAccumulator.IsValid())
	{
		FGaussianGlobalAccumulator* RawAccumulator = GlobalAccumulator.Release();
		ENQUEUE_RENDER_COMMAND(ReleaseGlobalAccumulator)(
			[RawAccumulator](FRHICommandListImmediate& RHICmdList)
			{
				RawAccumulator->Release();
				delete RawAccumulator;
			});
	}

	// Clear the view extension
	ViewExtension.Reset();
}

FNanoGSModule& FNanoGSModule::Get()
{
	return FModuleManager::LoadModuleChecked<FNanoGSModule>("NanoGS");
}

bool FNanoGSModule::IsAvailable()
{
	return FModuleManager::Get().IsModuleLoaded("NanoGS");
}

#undef LOCTEXT_NAMESPACE

IMPLEMENT_MODULE(FNanoGSModule, NanoGS)
