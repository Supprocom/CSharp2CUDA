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
    private readonly Lock cacheLock = new();
    private long cachedMemberKey = -1L;
    private ImmutableArray<CudaStorageMember> cachedStorageMembers;
    private int hasEmptySubobjectState;

    public TypeDeclarationSyntax Syntax { get; } = syntax;
    public INamedTypeSymbol Symbol { get; } = symbol;
    public INamedTypeSymbol DefinitionSymbol { get; } = definitionSymbol;
    public SemanticModel Model { get; } = model;
    public string EmittedName { get; } = emittedName;
    public bool IsExternal { get; } = isExternal;
    public bool IsRecord => Syntax is RecordDeclarationSyntax;
    public List<CudaFieldPlan> Fields { get; } = [];
    public List<CudaPropertyPlan> Properties { get; } = [];
    public CudaStructLayout? Layout { get; set; }
    public bool IsInlineArray { get; set; }
    public int InlineArrayLength { get; set; }

    public bool? HasEmptySubobject
    {
        get => Volatile.Read(ref hasEmptySubobjectState) switch
        {
            1 => false,
            2 => true,
            _ => null
        };
        set => Volatile.Write(ref hasEmptySubobjectState, value switch
        {
            false => 1,
            true => 2,
            null => 0
        });
    }

    // Fields and auto-property backing fields in the one order .NET stores them: the order in which Roslyn lists the
    // backing storage (source order; the parameters of a positional record first).
    public ImmutableArray<CudaStorageMember> StorageMembers
    {
        get
        {
            var key = ((long)Fields.Count << 32) | (uint)Properties.Count;
            if (Volatile.Read(ref cachedMemberKey) == key)
                return cachedStorageMembers;
            return ComputeStorageMembers(key);
        }
    }

    private ImmutableArray<CudaStorageMember> ComputeStorageMembers(long key)
    {
        lock (cacheLock)
        {
            if (cachedMemberKey == key)
                return cachedStorageMembers;

            var total = Fields.Count + Properties.Count;
            ImmutableArray<CudaStorageMember> result;
            if (total == 0)
            {
                result = [];
            }
            else
            {
                var members = new CudaStorageMember[total];
                var index = 0;
                foreach (ref readonly var plan in CollectionsMarshal.AsSpan(Fields))
                {
                    members[index++] = new CudaStorageMember(
                        plan.Symbol,
                        plan.Symbol.Type,
                        plan.InlineArrayLength,
                        plan.Declaration.Declaration.Type.GetLocation());
                }
                foreach (ref readonly var property in CollectionsMarshal.AsSpan(Properties))
                {
                    members[index++] = new CudaStorageMember(
                        property.Symbol,
                        property.Symbol.Type,
                        0,
                        property.TypeSyntax.GetLocation());
                }

                if (total == 1)
                {
                    result = ImmutableCollectionsMarshal.AsImmutableArray(members);
                }
                else
                {
                    var order = new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
                    foreach (var member in Symbol.GetMembers())
                    {
                        if (member is IFieldSymbol { IsStatic: false } stored)
                            order[stored.AssociatedSymbol ?? (ISymbol)stored] = order.Count;
                    }
                    result = members
                        .OrderBy(member => order.GetValueOrDefault(member.Symbol, int.MaxValue))
                        .ToImmutableArray();
                }
            }

            cachedStorageMembers = result;
            Volatile.Write(ref cachedMemberKey, key);
            return result;
        }
    }
}
