using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA.Emission;

internal sealed class CudaLayoutEngine(
    CudaSymbolCatalog symbols,
    IReadOnlyDictionary<INamedTypeSymbol, CudaStructPlan> structures)
{
    private ConcurrentDictionary<INamedTypeSymbol, CudaStructLayout>? layouts;
    private ConcurrentDictionary<INamedTypeSymbol, (int Size, int Alignment)>? typeLayouts;
    private ConcurrentDictionary<INamedTypeSymbol, bool>? emptyStructs;
    private ConcurrentDictionary<INamedTypeSymbol, bool>? hasEmptySubobjects;

    private static ConcurrentDictionary<INamedTypeSymbol, TValue> EnsureCache<TValue>(
        ref ConcurrentDictionary<INamedTypeSymbol, TValue>? field)
    {
        var created = new ConcurrentDictionary<INamedTypeSymbol, TValue>(SymbolEqualityComparer.Default);
        return Interlocked.CompareExchange(ref field, created, null) ?? created;
    }

    public bool TryGetLayout(
        CudaStructPlan structure,
        out CudaStructLayout layout,
        out string reason)
    {
        var active = new ActiveStructSet();
        return TryGetLayoutCore(structure, ref active, out layout, out reason);
    }

    private bool TryGetLayoutCore(
        CudaStructPlan structure,
        ref ActiveStructSet active,
        out CudaStructLayout layout,
        out string reason)
    {
        if (structure.Layout is { } precomputed)
        {
            layout = precomputed;
            reason = string.Empty;
            return true;
        }
        if (Volatile.Read(ref layouts) is { } layoutCache &&
            layoutCache.TryGetValue(structure.Symbol, out layout!))
        {
            reason = string.Empty;
            return true;
        }
        if (!active.Add(structure.Symbol))
        {
            layout = null!;
            reason = "the structure layout is recursive";
            return false;
        }

        try
        {
            return TryComputeLayout(structure, ref active, out layout, out reason);
        }
        catch (OverflowException)
        {
            layout = null!;
            reason = "the computed layout exceeds supported size limits";
            return false;
        }
        finally
        {
            active.Remove(structure.Symbol);
        }
    }

    private bool TryComputeLayout(
        CudaStructPlan structure,
        ref ActiveStructSet active,
        out CudaStructLayout layout,
        out string reason)
    {
        ReadStructLayoutAttributes(structure, out var attribute, out var cudaAlign);
        if (!TryReadLayoutOptions(attribute, out var pack, out var explicitLayout, out reason) ||
            !TryBuildFieldLayouts(structure, pack, explicitLayout, ref active,
                out var fields, out var maximumEnd, out var structureAlignment, out reason))
        {
            layout = null!;
            return false;
        }

        if (cudaAlign > structureAlignment)
            structureAlignment = cudaAlign;
        var declaredSize = GetNamedInt(attribute, "Size");
        var computedSize = Align(Math.Max(1, maximumEnd), structureAlignment);
        if (declaredSize > 0)
        {
            if (declaredSize < computedSize)
            {
                layout = null!;
                reason = $"declared size {declaredSize} is smaller than {computedSize}";
                return false;
            }
            computedSize = Align(declaredSize, structureAlignment);
        }

        layout = new CudaStructLayout(
            computedSize, structureAlignment, pack, explicitLayout, fields);
        (Volatile.Read(ref layouts) ?? EnsureCache(ref layouts)).TryAdd(structure.Symbol, layout);
        reason = string.Empty;
        return true;
    }

    private void ReadStructLayoutAttributes(
        CudaStructPlan structure,
        out AttributeData? structLayoutAttribute,
        out int cudaAlign)
    {
        structLayoutAttribute = null;
        cudaAlign = 0;
        if (structure.Syntax.AttributeLists.Count == 0 && !HasPartialModifier(structure.Syntax.Modifiers))
            return;
        var attributes = structure.Symbol.GetAttributes();
        if (attributes.IsEmpty)
            return;
        foreach (var attribute in attributes)
        {
            if (attribute.AttributeClass is not { Arity: 0, ContainingType: null } attrClass)
                continue;
            if (structLayoutAttribute is null &&
                string.Equals(attrClass.Name, "StructLayoutAttribute", StringComparison.Ordinal) &&
                symbols.IsAttributeType(attrClass, CudaEmissionPlan.StructLayoutAttributeName))
            {
                structLayoutAttribute = attribute;
            }
            else if (cudaAlign == 0 &&
                IsFunctionsAttribute(attrClass, "CudaAlignAttribute") &&
                attribute.ConstructorArguments is [{ Kind: TypedConstantKind.Primitive, Value: int bytes }] &&
                bytes > 0 &&
                (bytes & (bytes - 1)) == 0)
            {
                cudaAlign = bytes;
            }
        }
    }

    private static bool HasPartialModifier(SyntaxTokenList modifiers)
    {
        for (var i = 0; i < modifiers.Count; i++)
        {
            if (modifiers[i].RawKind == (int)SyntaxKind.PartialKeyword)
                return true;
        }
        return false;
    }

    private static bool TryReadLayoutOptions(
        AttributeData? attribute,
        out int pack,
        out bool explicitLayout,
        out string reason)
    {
        var layoutKind = GetLayoutKind(attribute);
        explicitLayout = layoutKind == LayoutKind.Explicit;
        pack = 0;
        if (layoutKind == LayoutKind.Auto)
        {
            reason = "automatic layout is not supported";
            return false;
        }
        if (layoutKind is not (LayoutKind.Sequential or LayoutKind.Explicit))
        {
            reason = $"layout kind {layoutKind:D} is not supported";
            return false;
        }
        pack = GetNamedInt(attribute, "Pack");
        if (pack == 0)
            pack = 8;
        if (pack is not (1 or 2 or 4 or 8 or 16 or 32 or 64 or 128))
        {
            reason = $"pack value {pack} is invalid";
            return false;
        }
        reason = string.Empty;
        return true;
    }

    // StructLayout(3) binds to the constructor that takes a short, StructLayout(LayoutKind.Auto) to the other one.
    // Without the attribute C# gives a structure sequential layout.
    public static LayoutKind GetLayoutKind(AttributeData? attribute) =>
        attribute is { ConstructorArguments: [{ Value: { } value }] }
            ? value switch
            {
                int intValue => (LayoutKind)intValue,
                short shortValue => (LayoutKind)shortValue,
                _ => (LayoutKind)Convert.ToInt32(value, CultureInfo.InvariantCulture)
            }
            : LayoutKind.Sequential;

    private bool TryBuildFieldLayouts(
        CudaStructPlan structure,
        int pack,
        bool explicitLayout,
        ref ActiveStructSet active,
        out ImmutableArray<CudaFieldLayout> fields,
        out int maximumEnd,
        out int structureAlignment,
        out string reason)
    {
        var storageMembers = structure.StorageMembers;
        maximumEnd = 0;
        structureAlignment = 1;
        fields = [];
        if (storageMembers.IsEmpty)
        {
            reason = string.Empty;
            return true;
        }
        var builder = ImmutableArray.CreateBuilder<CudaFieldLayout>(storageMembers.Length);
        var offset = 0;
        Dictionary<ITypeSymbol, HashSet<int>>? emptyOffsets = null;
        foreach (var member in storageMembers)
        {
            if (!TryGetFieldLayout(member, pack, explicitLayout, offset, ref active,
                    out var fieldLayout, out var hasNoUniqueAddress, out reason))
            {
                return false;
            }
            structureAlignment = Math.Max(structureAlignment, fieldLayout.Alignment);
            if (IsNoUniqueEmpty(member, hasNoUniqueAddress))
            {
                if (!explicitLayout)
                {
                    var place = PlaceFieldSubobjects(fieldLayout, ref active, ref emptyOffsets);
                    fieldLayout = fieldLayout with { Offset = place, Size = 0 };
                    maximumEnd = Math.Max(maximumEnd, checked(place + 1));
                }
                builder.Add(fieldLayout);
                continue;
            }
            if (!explicitLayout && HasEmptySubobjectMember(member, ref active))
            {
                var place = PlaceFieldSubobjects(fieldLayout, ref active, ref emptyOffsets);
                if (place != fieldLayout.Offset)
                    fieldLayout = fieldLayout with { Offset = place };
            }
            builder.Add(fieldLayout);
            var fieldEnd = checked(fieldLayout.Offset + fieldLayout.Size);
            maximumEnd = Math.Max(maximumEnd, fieldEnd);
            if (!explicitLayout)
                offset = fieldEnd;
        }
        fields = builder.MoveToImmutable();
        reason = string.Empty;
        return true;
    }

    private bool HasEmptySubobjectMember(CudaStorageMember member, ref ActiveStructSet active) =>
        member.ElementType is INamedTypeSymbol { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None } named &&
        HasAnyEmptySubobject(named, ref active);

    private bool TryGetFieldLayout(
        CudaStorageMember field,
        int pack,
        bool explicitLayout,
        int offset,
        ref ActiveStructSet active,
        out CudaFieldLayout layout,
        out bool hasNoUniqueAddress,
        out string reason)
    {
        ReadFieldAttributes(field, out var offsetAttribute, out hasNoUniqueAddress);
        if (!explicitLayout && offsetAttribute is not null)
        {
            layout = null!;
            reason = $"field '{field.Symbol.Name}' has an offset in sequential layout";
            return false;
        }
        if (explicitLayout && offsetAttribute?.ConstructorArguments is not [{ Value: int { } }])
        {
            layout = null!;
            reason = $"field '{field.Symbol.Name}' requires one nonnegative field offset";
            return false;
        }

        if (!TryGetTypeLayoutCore(field.ElementType, ref active, out var size, out var alignment, out reason))
        {
            layout = null!;
            reason = $"field '{field.Symbol.Name}' {reason}";
            return false;
        }
        if (field.InlineArrayLength > 0)
            size = checked(size * field.InlineArrayLength);
        var typeAlignment = alignment;
        alignment = Math.Min(alignment, pack);
        var fieldOffset = explicitLayout
            ? (int)offsetAttribute!.ConstructorArguments[0].Value!
            : Align(offset, alignment);
        if (fieldOffset < 0)
        {
            layout = null!;
            reason = $"field '{field.Symbol.Name}' has a negative field offset";
            return false;
        }
        if (fieldOffset % alignment != 0)
        {
            layout = null!;
            reason = $"field '{field.Symbol.Name}' has an unaligned explicit offset";
            return false;
        }
        layout = new CudaFieldLayout(field, fieldOffset, size, alignment) { TypeAlignment = typeAlignment };
        reason = string.Empty;
        return true;
    }

    private void ReadFieldAttributes(
        CudaStorageMember field,
        out AttributeData? offsetAttribute,
        out bool hasNoUniqueAddress)
    {
        offsetAttribute = null;
        hasNoUniqueAddress = false;
        var isField = field.Symbol is IFieldSymbol;
        if (!isField &&
            (field.InlineArrayLength != 0 ||
             field.ElementType is not INamedTypeSymbol { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None }))
        {
            return;
        }
        var attributes = field.Symbol.GetAttributes();
        if (attributes.IsEmpty)
            return;
        foreach (var attribute in attributes)
        {
            if (attribute.AttributeClass is not { Arity: 0, ContainingType: null } attrClass)
                continue;
            if (isField &&
                offsetAttribute is null &&
                string.Equals(attrClass.Name, "FieldOffsetAttribute", StringComparison.Ordinal) &&
                symbols.IsAttributeType(attrClass, CudaEmissionPlan.FieldOffsetAttributeName))
            {
                offsetAttribute = attribute;
            }
            else if (!hasNoUniqueAddress && IsFunctionsAttribute(attrClass, "CudaNoUniqueAddressAttribute"))
            {
                hasNoUniqueAddress = true;
            }
        }
    }

    internal bool TryGetTypeLayout(
        ITypeSymbol type,
        out int size,
        out int alignment,
        out string reason)
    {
        var active = new ActiveStructSet();
        return TryGetTypeLayoutCore(type, ref active, out size, out alignment, out reason);
    }

    private bool TryGetTypeLayoutCore(
        ITypeSymbol type,
        ref ActiveStructSet active,
        out int size,
        out int alignment,
        out string reason)
    {
        var specialType = type.SpecialType;
        if (specialType != SpecialType.None)
        {
            if (TryGetSpecialTypeLayout(specialType, out size, out alignment))
            {
                reason = string.Empty;
                return true;
            }
            if (type.IsNativeIntegerType &&
                specialType is SpecialType.System_IntPtr or SpecialType.System_UIntPtr)
            {
                size = alignment = 8;
                reason = string.Empty;
                return true;
            }
            size = alignment = 0;
            reason = "uses an unsupported field type";
            return false;
        }
        if (type is IPointerTypeSymbol)
        {
            size = alignment = 8;
            reason = string.Empty;
            return true;
        }
        if (type is not INamedTypeSymbol named)
        {
            size = alignment = 0;
            reason = "uses an unsupported field type";
            return false;
        }
        if (named.TypeKind == TypeKind.Enum &&
            named.EnumUnderlyingType is { } underlying &&
            TryGetSpecialTypeLayout(underlying.SpecialType, out size, out alignment))
        {
            reason = string.Empty;
            return true;
        }
        if (named.TypeKind != TypeKind.Struct)
        {
            size = alignment = 0;
            reason = "uses an unsupported field type";
            return false;
        }
        return TryGetNamedStructLayout(named, ref active, out size, out alignment, out reason);
    }

    private bool TryGetNamedStructLayout(
        INamedTypeSymbol named,
        ref ActiveStructSet active,
        out int size,
        out int alignment,
        out string reason)
    {
        if (Volatile.Read(ref typeLayouts) is { } cache && cache.TryGetValue(named, out var cached))
        {
            size = cached.Size;
            alignment = cached.Alignment;
            reason = string.Empty;
            return true;
        }
        if (!TryComputeNamedStructLayout(named, ref active, out size, out alignment, out reason))
            return false;
        (Volatile.Read(ref typeLayouts) ?? EnsureCache(ref typeLayouts)).TryAdd(named, (size, alignment));
        return true;
    }

    private bool TryComputeNamedStructLayout(
        INamedTypeSymbol named,
        ref ActiveStructSet active,
        out int size,
        out int alignment,
        out string reason)
    {
        if ((named.Name is "CLong" or "CULong" or "Half" || IsFunctionsNamespace(named.ContainingNamespace)) &&
            TryGetFunctionsStructScalarLayout(named, out size, out alignment))
        {
            reason = string.Empty;
            return true;
        }
        if (structures.TryGetValue(named, out var nested) &&
            TryGetLayoutCore(nested, ref active, out var nestedLayout, out reason))
        {
            size = nestedLayout.Size;
            alignment = nestedLayout.Alignment;
            return true;
        }

        size = alignment = 0;
        reason = "uses an unsupported field type";
        return false;
    }

    private static bool TryGetSpecialTypeLayout(SpecialType specialType, out int size, out int alignment)
    {
        (size, alignment) = specialType switch
        {
            SpecialType.System_Boolean or
            SpecialType.System_SByte or
            SpecialType.System_Byte => (1, 1),
            SpecialType.System_Int16 or
            SpecialType.System_UInt16 or
            SpecialType.System_Char => (2, 2),
            SpecialType.System_Int32 or
            SpecialType.System_UInt32 or
            SpecialType.System_Single => (4, 4),
            SpecialType.System_Int64 or
            SpecialType.System_UInt64 or
            SpecialType.System_Double => (8, 8),
            _ => (0, 0)
        };
        return size != 0;
    }

    private static bool TryGetFunctionsStructScalarLayout(
        INamedTypeSymbol named,
        out int size,
        out int alignment)
    {
        if (CudaFunctionsMetadata.IsCLongOrCULong(named))
        {
            size = alignment = 8;
            return true;
        }
        if (CudaFunctionsMetadata.IsHalf(named))
        {
            size = alignment = 2;
            return true;
        }
        if (CudaFunctionsMetadata.IsInFunctionsNamespace(named) &&
            CudaFunctionsMetadata.TryGetCudaName(named, out var cudaName) &&
            string.Equals(cudaName, "wchar_t", StringComparison.Ordinal))
        {
            size = alignment = 4;
            return true;
        }
        size = alignment = 0;
        return false;
    }

    private bool IsNoUniqueEmpty(CudaStorageMember field, bool hasNoUniqueAddress) =>
        hasNoUniqueAddress &&
        field.InlineArrayLength == 0 &&
        field.ElementType is INamedTypeSymbol { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None } named &&
        IsEmptyStruct(named);

    private static bool IsFunctionsNamespace(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "Functions",
            ContainingNamespace:
            {
                Name: "CSharp2CUDA",
                ContainingNamespace:
                {
                    Name: "Supprocom",
                    ContainingNamespace.IsGlobalNamespace: true
                }
            }
        };

    private static bool IsFunctionsAttribute(INamedTypeSymbol? attributeClass, string simpleName) =>
        attributeClass is { Arity: 0, ContainingType: null } &&
        string.Equals(attributeClass.Name, simpleName, StringComparison.Ordinal) &&
        IsFunctionsNamespace(attributeClass.ContainingNamespace);

    private bool IsEmptyStruct(INamedTypeSymbol named)
    {
        if (named.TypeKind != TypeKind.Struct || named.SpecialType != SpecialType.None)
            return false;
        if (Volatile.Read(ref emptyStructs) is { } cache && cache.TryGetValue(named, out var cached))
            return cached;
        var visited = new ActiveStructSet();
        var result = IsEmptyStruct(named, ref visited);
        (Volatile.Read(ref emptyStructs) ?? EnsureCache(ref emptyStructs)).TryAdd(named, result);
        return result;
    }

    private static bool IsEmptyStruct(ITypeSymbol type, ref ActiveStructSet visited)
    {
        if (type is not INamedTypeSymbol { TypeKind: TypeKind.Struct } named ||
            type.SpecialType != SpecialType.None ||
            !visited.Add(named))
        {
            return false;
        }
        foreach (var member in named.GetMembers())
        {
            if (member is IFieldSymbol { IsStatic: false } field && !IsEmptyStruct(field.Type, ref visited))
                return false;
        }
        return !CudaFunctionsMetadata.IsFunctionsNamedType(named);
    }

    private bool HasAnyEmptySubobject(INamedTypeSymbol named, ref ActiveStructSet active)
    {
        if (structures.TryGetValue(named, out var plan) && plan.HasEmptySubobject is { } planCached)
            return planCached;
        if (plan is null &&
            Volatile.Read(ref hasEmptySubobjects) is { } cache &&
            cache.TryGetValue(named, out var cached))
        {
            return cached;
        }
        var result = IsEmptyStruct(named);
        if (!result &&
            plan is not null &&
            TryGetLayoutCore(plan, ref active, out var layout, out _))
        {
            foreach (var field in layout.Fields)
            {
                if (field.Member.ElementType is INamedTypeSymbol { TypeKind: TypeKind.Struct } fieldNamed &&
                    fieldNamed.SpecialType == SpecialType.None &&
                    HasAnyEmptySubobject(fieldNamed, ref active))
                {
                    result = true;
                    break;
                }
            }
        }
        if (plan is not null)
            plan.HasEmptySubobject = result;
        else
            (Volatile.Read(ref hasEmptySubobjects) ?? EnsureCache(ref hasEmptySubobjects)).TryAdd(named, result);
        return result;
    }

    private int PlaceFieldSubobjects(
        CudaFieldLayout fieldLayout,
        ref ActiveStructSet active,
        ref Dictionary<ITypeSymbol, HashSet<int>>? emptyOffsets)
    {
        var place = fieldLayout.Offset;
        List<(ITypeSymbol Type, int RelativeOffset)>? candidateSubobjects = null;
        CollectFieldEmptySubobjects(fieldLayout.Member, fieldLayout.Size, 0, ref active, ref candidateSubobjects);
        if (candidateSubobjects is null)
            return place;
        if (emptyOffsets is not null)
        {
            while (HasEmptyOffsetConflict(candidateSubobjects, place, emptyOffsets))
                place = checked(place + fieldLayout.Alignment);
        }
        emptyOffsets ??= new Dictionary<ITypeSymbol, HashSet<int>>(SymbolEqualityComparer.Default);
        foreach (ref readonly var item in CollectionsMarshal.AsSpan(candidateSubobjects))
            AddEmptyOffset(item.Type, checked(place + item.RelativeOffset), emptyOffsets);
        return place;
    }

    private void CollectFieldEmptySubobjects(
        CudaStorageMember member,
        int size,
        int baseOffset,
        ref ActiveStructSet active,
        ref List<(ITypeSymbol Type, int RelativeOffset)>? items)
    {
        if (member.InlineArrayLength > 0)
        {
            var stride = size / member.InlineArrayLength;
            for (var index = 0; index < member.InlineArrayLength; index++)
                CollectEmptySubobjectList(member.ElementType, checked(baseOffset + (index * stride)), ref active, ref items);
            return;
        }
        CollectEmptySubobjectList(member.ElementType, baseOffset, ref active, ref items);
    }

    private void CollectEmptySubobjectList(
        ITypeSymbol type,
        int baseOffset,
        ref ActiveStructSet active,
        ref List<(ITypeSymbol Type, int RelativeOffset)>? items)
    {
        if (type is not INamedTypeSymbol named ||
            type.SpecialType != SpecialType.None ||
            !HasAnyEmptySubobject(named, ref active))
        {
            return;
        }
        if (IsEmptyStruct(named))
        {
            items ??= [];
            items.Add((named, baseOffset));
        }
        if (!structures.TryGetValue(named, out var nested) ||
            !TryGetLayoutCore(nested, ref active, out var nestedLayout, out _))
        {
            return;
        }
        foreach (var field in nestedLayout.Fields)
            CollectFieldEmptySubobjects(field.Member, field.Size, checked(baseOffset + field.Offset), ref active, ref items);
    }

    private static bool HasEmptyOffsetConflict(
        List<(ITypeSymbol Type, int RelativeOffset)> candidateSubobjects,
        int place,
        Dictionary<ITypeSymbol, HashSet<int>> emptyOffsets)
    {
        foreach (ref readonly var item in CollectionsMarshal.AsSpan(candidateSubobjects))
        {
            if (emptyOffsets.TryGetValue(item.Type, out var used) && used.Contains(checked(place + item.RelativeOffset)))
                return true;
        }
        return false;
    }

    private static void AddEmptyOffset(
        ITypeSymbol subType,
        int offset,
        Dictionary<ITypeSymbol, HashSet<int>> emptyOffsets)
    {
        if (!emptyOffsets.TryGetValue(subType, out var used))
        {
            used = [];
            emptyOffsets.Add(subType, used);
        }
        used.Add(offset);
    }

    private static int GetNamedInt(AttributeData? attribute, string name)
    {
        if (attribute is null)
            return 0;
        foreach (var argument in attribute.NamedArguments)
        {
            if (string.Equals(argument.Key, name, StringComparison.Ordinal) && argument.Value.Value is int value)
                return value;
        }
        return 0;
    }

    private static int Align(int value, int alignment) =>
        checked((value + alignment - 1) / alignment * alignment);

    private struct ActiveStructSet
    {
        private INamedTypeSymbol? first;
        private HashSet<INamedTypeSymbol>? set;

        public bool Add(INamedTypeSymbol symbol)
        {
            if (set is not null)
                return set.Add(symbol);
            if (first is null)
            {
                first = symbol;
                return true;
            }
            if (SymbolEqualityComparer.Default.Equals(first, symbol))
                return false;
            set = new HashSet<INamedTypeSymbol>(SymbolEqualityComparer.Default) { first, symbol };
            return true;
        }

        public void Remove(INamedTypeSymbol symbol)
        {
            if (set is not null)
                set.Remove(symbol);
            else if (first is not null && SymbolEqualityComparer.Default.Equals(first, symbol))
                first = null;
        }
    }
}
