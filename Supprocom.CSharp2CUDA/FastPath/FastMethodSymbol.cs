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
    bool noInline)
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
}
