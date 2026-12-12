using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>A blittable struct of primitive fields: its fully qualified C# name and its fields in declaration order.</summary>
public sealed record ShapeStruct(string Name, ImmutableArray<ShapeField> Fields)
{
    public string SimpleName => Name[(Name.LastIndexOf('.') + 1)..];
}
