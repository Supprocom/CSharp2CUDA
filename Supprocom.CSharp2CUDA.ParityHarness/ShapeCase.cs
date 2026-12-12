using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>
/// A chunk 2 case: a device function whose parameters may be arrays, structs or enums, and that may mutate its arrays.
/// The result compared is the return value (primitive, struct or none) followed by the final contents of every mutable array.
/// </summary>
/// <param name="Id">A unique, stable name.</param>
/// <param name="Group">Cases of one group are translated and compiled together.</param>
/// <param name="Category">The report category.</param>
/// <param name="Sources">The C# files the case needs (the class under test, and any struct or enum it uses).</param>
/// <param name="Call">The expression that names the method, including type arguments, such as <c>Ns.Class.Method</c> or <c>Ns.Class.Choose&lt;int&gt;</c>.</param>
/// <param name="Parameters">The parameters, in order.</param>
/// <param name="Return">The return, or null for void.</param>
public sealed record ShapeCase(
    string Id,
    string Group,
    string Category,
    ImmutableArray<CudaSourceText> Sources,
    string Call,
    ImmutableArray<ShapeParam> Parameters,
    ShapeParam? Return)
{
    public string Signature =>
        $"{Call}({string.Join(", ", Parameters.Select(static parameter => parameter.Describe()))}) -> {Return?.Describe() ?? "void"}";
}
