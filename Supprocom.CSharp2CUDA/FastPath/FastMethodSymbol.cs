namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed class FastMethodSymbol(
    string name,
    string emittedName,
    CudaFunctionKind kind,
    bool isExternal,
    bool emitsDeclaration,
    bool externC,
    bool isPure,
    FastType returnType,
    FastParamSymbol[] parameters,
    FastMethodDecl declaration,
    string filePath,
    string? launchBounds,
    int? maxRegisters,
    bool forceInline,
    bool noInline,
    FastAccessibility effectiveAccessibility = FastAccessibility.Internal,
    string? containingClass = null,
    string? containingNamespace = null,
    bool hasSystemUsing = false,
    bool hasFunctionsUsing = false,
    bool hasStaticCudaCallsUsing = false)
{
    public string Name { get; } = name;

    public string EmittedName { get; } = emittedName;

    public CudaFunctionKind Kind { get; } = kind;

    public bool IsExternal { get; } = isExternal;

    public bool EmitsDeclaration { get; } = emitsDeclaration;

    public bool ExternC { get; } = externC;

    public bool IsPure { get; set; } = isPure;

    public FastType ReturnType { get; } = returnType;

    public FastParamSymbol[] Parameters { get; } = parameters;

    public FastMethodDecl Declaration { get; } = declaration;

    public string FilePath { get; } = filePath;

    public string? LaunchBounds { get; } = launchBounds;

    public int? MaxRegisters { get; } = maxRegisters;

    public bool ForceInline { get; } = forceInline;

    public bool NoInline { get; } = noInline;

    public FastAccessibility EffectiveAccessibility { get; } = effectiveAccessibility;

    public string? ContainingClass { get; } = containingClass;

    public string? Namespace { get; } = containingNamespace;

    public bool HasSystemUsing { get; } = hasSystemUsing;

    public bool HasFunctionsUsing { get; } = hasFunctionsUsing;

    public bool HasStaticCudaCallsUsing { get; } = hasStaticCudaCallsUsing;
}
