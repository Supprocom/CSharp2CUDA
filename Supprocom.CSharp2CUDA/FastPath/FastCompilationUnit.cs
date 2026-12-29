namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastCompilationUnit(
    FastSourceFile SourceFile,
    FastUsingDirective[] Usings,
    string? Namespace,
    FastStructDecl[] TopLevelStructs,
    FastClassDecl[] Classes,
    FastAssemblyAttr[]? AssemblyAttributes = null);
