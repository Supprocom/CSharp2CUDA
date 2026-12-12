namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>A parameter (or return) of a chunk 2 case.</summary>
public sealed record ShapeParam
{
    public required ShapeKind Kind { get; init; }

    /// <summary>The scalar type (an enum's underlying type), or the array's element type.</summary>
    public ParityType Type { get; init; }

    public ArrayForm Form { get; init; }

    public ShapeStruct? Struct { get; init; }

    /// <summary>The fully qualified enum name when the scalar is an enum.</summary>
    public string? EnumName { get; init; }

    /// <summary>Whether the generated inputs include the empty array.</summary>
    public bool AllowEmpty { get; init; } = true;

    /// <summary>An array the callee may write to: <c>T[]</c> and <c>Span&lt;T&gt;</c> (the output includes its contents).</summary>
    public bool IsMutableArray => Kind == ShapeKind.Array && Form != ArrayForm.ReadOnlySpan;

    public static ShapeParam Scalar(ParityType type) => new() { Kind = ShapeKind.Scalar, Type = type };

    public static ShapeParam Enum(string name, ParityType underlying) =>
        new() { Kind = ShapeKind.Scalar, Type = underlying, EnumName = name };

    public static ShapeParam Array(ParityType element, ArrayForm form, bool allowEmpty = true) =>
        new() { Kind = ShapeKind.Array, Type = element, Form = form, AllowEmpty = allowEmpty };

    public static ShapeParam OfStruct(ShapeStruct shape) => new() { Kind = ShapeKind.Struct, Struct = shape };

    public string Describe() => Kind switch
    {
        ShapeKind.Scalar => EnumName ?? ParityTypes.Keyword(Type),
        ShapeKind.Array => Form switch
        {
            ArrayForm.Span => $"Span<{ParityTypes.Keyword(Type)}>",
            ArrayForm.ReadOnlySpan => $"ReadOnlySpan<{ParityTypes.Keyword(Type)}>",
            _ => ParityTypes.Keyword(Type) + "[]",
        },
        _ => Struct!.SimpleName,
    };
}
