using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.Emission;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA;

internal sealed class CudaStructPlan(
    TypeDeclarationSyntax syntax,
    INamedTypeSymbol symbol,
    INamedTypeSymbol definitionSymbol,
    SemanticModel model,
    string emittedName,
    bool isExternal)
{
    public TypeDeclarationSyntax Syntax { get; } = syntax;
    public INamedTypeSymbol Symbol { get; } = symbol;
    public INamedTypeSymbol DefinitionSymbol { get; } = definitionSymbol;
    public SemanticModel Model { get; } = model;
    public string EmittedName { get; } = emittedName;
    public bool IsExternal { get; } = isExternal;
    public bool IsPositionalRecord => Syntax is RecordDeclarationSyntax { ParameterList: not null };
    public List<CudaFieldPlan> Fields { get; } = [];
    public List<CudaPropertyPlan> Properties { get; } = [];
    public CudaStructLayout? Layout { get; set; }
    public bool IsInlineArray { get; set; }
    public int InlineArrayLength { get; set; }

    // Fields and auto-property backing fields in the one order .NET stores them: the order in which Roslyn lists the
    // backing storage (source order; the parameters of a positional record first).
    public ImmutableArray<CudaStorageMember> StorageMembers
    {
        get
        {
            var order = new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
            foreach (var field in Symbol.GetMembers().OfType<IFieldSymbol>().Where(static field => !field.IsStatic))
                order[field.AssociatedSymbol ?? (ISymbol)field] = order.Count;
            return Fields
                .Select(static field => new CudaStorageMember(
                    field.Symbol,
                    field.Symbol.Type,
                    field.InlineArrayLength,
                    field.Declaration.Declaration.Type.GetLocation()))
                .Concat(Properties.Select(static property => new CudaStorageMember(
                    property.Symbol,
                    property.Symbol.Type,
                    0,
                    property.TypeSyntax.GetLocation())))
                .OrderBy(member => order.GetValueOrDefault(member.Symbol, int.MaxValue))
                .ToImmutableArray();
        }
    }
}

internal sealed record CudaStorageMember(
    ISymbol Symbol,
    ITypeSymbol Type,
    int InlineArrayLength,
    Location TypeLocation)
{
    public ITypeSymbol ElementType => GetElementType(Type, InlineArrayLength);

    // A pointer-typed member with an inline length is a fixed buffer or [CudaInlineArray] storage and its element is
    // the pointee. The element field of an [InlineArray] structure already has the element type.
    public static ITypeSymbol GetElementType(ITypeSymbol type, int inlineArrayLength) =>
        inlineArrayLength > 0 && type is IPointerTypeSymbol pointer ? pointer.PointedAtType : type;
}
