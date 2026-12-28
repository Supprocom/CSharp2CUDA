namespace Supprocom.CSharp2CUDA;

internal enum CudaCallKind
{
    PlannedFunction,
    Direct,
    SliceView,
    AsSpanView,
    ClearView,
    FillView,
    CopyView,
    TryCopyView,
    Unroll,
    AnyOrder,
    FunctionsCall,
    FunctionsLaunch,
    FunctionsClusterLaunch,
    FunctionsTileLaunch,
    FunctionsShared,
    FunctionsSharedArray,
    FunctionsSharedDynamic,
    FunctionsVolatileLoad,
    FunctionsVolatileStore,
    FunctionsAtomicRefMethod,
    FunctionsNewArray,
    FunctionsDeleteArray,
    CompareTo,
    SizeOf,
    UnsafeAdd,
    UnsafeAreSame,
    UnsafeIsAddressLessThan,
    UnsafeByteOffset
}
