using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Compilation;

namespace Supprocom.CSharp2CUDA.Emission;

internal sealed class CudaLayoutEngine(
    CudaSymbolCatalog symbols,
    IReadOnlyDictionary<INamedTypeSymbol, CudaStructPlan> structures)
{
    // The pack of a structure that sets none. The widest field a layout can hold has this many bytes, so it
    // moves no field.
    public const int DefaultPack = sizeof(ulong);

    // CUDA Toolkit 12.0 release notes: 32-bit compilation is removed from CUDA 12.0 and later.
    private const int PointerSize = sizeof(ulong);

    // A C++ object occupies at least one byte.
    private const int MinimumStructureSize = sizeof(byte);

    private readonly Dictionary<INamedTypeSymbol, CudaStructLayout> layouts =
        new(SymbolEqualityComparer.Default);
    private readonly HashSet<INamedTypeSymbol> active = new(SymbolEqualityComparer.Default);

    public bool TryGetLayout(
        CudaStructPlan structure,
        [NotNullWhen(true)] out CudaStructLayout? layout,
        out string reason)
    {
        if (layouts.TryGetValue(structure.Symbol, out layout))
        {
            reason = string.Empty;
            return true;
        }
        if (!active.Add(structure.Symbol))
        {
            layout = null;
            reason = "the structure layout is recursive";
            return false;
        }

        try
        {
            return TryComputeLayout(structure, out layout, out reason);
        }
        catch (OverflowException)
        {
            layout = null;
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
        [NotNullWhen(true)] out CudaStructLayout? layout,
        out string reason)
    {
        var attribute = symbols.GetStructLayoutAttribute(structure.Symbol);
        if (!TryReadLayoutOptions(attribute, out var pack, out var explicitLayout, out reason) ||
            !TryBuildFieldLayouts(structure, pack, explicitLayout,
                out var fields, out var maximumEnd, out var structureAlignment, out reason))
        {
            layout = null;
            return false;
        }

        var declaredSize = GetNamedInt(attribute, "Size");
        var computedSize = Math.Max(MinimumStructureSize, Align(maximumEnd, structureAlignment));
        if (declaredSize > 0)
        {
            if (declaredSize < computedSize)
            {
                layout = null;
                reason = $"declared size {declaredSize} is smaller than {computedSize}";
                return false;
            }
            computedSize = Align(declaredSize, structureAlignment);
        }

        layout = new CudaStructLayout(
            computedSize, structureAlignment, pack, explicitLayout, fields);
        layouts.Add(structure.Symbol, layout);
        reason = string.Empty;
        return true;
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
            pack = DefaultPack;
        // The values Microsoft documents for StructLayoutAttribute.Pack; 0, the default, is replaced above.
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
            ? (LayoutKind)Convert.ToInt32(value, CultureInfo.InvariantCulture)
            : LayoutKind.Sequential;

    private bool TryBuildFieldLayouts(
        CudaStructPlan structure,
        int pack,
        bool explicitLayout,
        out ImmutableArray<CudaFieldLayout> fields,
        out int maximumEnd,
        out int structureAlignment,
        out string reason)
    {
        var builder = ImmutableArray.CreateBuilder<CudaFieldLayout>();
        var offset = 0;
        maximumEnd = 0;
        structureAlignment = sizeof(byte);
        fields = [];
        foreach (var member in structure.StorageMembers)
        {
            if (!TryGetFieldLayout(member, pack, explicitLayout, offset, out var fieldLayout, out reason))
                return false;
            builder.Add(fieldLayout);
            var fieldEnd = checked(fieldLayout.Offset + fieldLayout.Size);
            maximumEnd = Math.Max(maximumEnd, fieldEnd);
            if (!explicitLayout)
                offset = fieldEnd;
            structureAlignment = Math.Max(structureAlignment, fieldLayout.Alignment);
        }
        fields = builder.ToImmutable();
        reason = string.Empty;
        return true;
    }

    private bool TryGetFieldLayout(
        CudaStorageMember field,
        int pack,
        bool explicitLayout,
        int offset,
        [NotNullWhen(true)] out CudaFieldLayout? layout,
        out string reason)
    {
        var offsetAttribute = field.Symbol is IFieldSymbol symbol ? symbols.GetFieldOffsetAttribute(symbol) : null;
        if (!explicitLayout && offsetAttribute is not null)
        {
            layout = null;
            reason = $"field '{field.Symbol.Name}' has an offset in sequential layout";
            return false;
        }
        int? declaredOffset = offsetAttribute?.ConstructorArguments is [{ Value: int value }] ? value : null;
        if (explicitLayout && declaredOffset is null)
        {
            layout = null;
            reason = $"field '{field.Symbol.Name}' requires one nonnegative field offset";
            return false;
        }

        if (!TryGetTypeLayout(field.ElementType, out var size, out var alignment, out reason))
        {
            layout = null;
            reason = $"field '{field.Symbol.Name}' {reason}";
            return false;
        }
        if (field.InlineArrayLength > 0)
            size = checked(size * field.InlineArrayLength);
        alignment = Math.Min(alignment, pack);
        // Only a field of an explicit layout has a declared offset: the two checks above refuse the other cases.
        var fieldOffset = declaredOffset ?? Align(offset, alignment);
        if (fieldOffset < 0)
        {
            layout = null;
            reason = $"field '{field.Symbol.Name}' has a negative field offset";
            return false;
        }
        if (fieldOffset % alignment != 0)
        {
            layout = null;
            reason = $"field '{field.Symbol.Name}' has an unaligned explicit offset";
            return false;
        }
        layout = new CudaFieldLayout(field, fieldOffset, size, alignment);
        reason = string.Empty;
        return true;
    }

    private bool TryGetTypeLayout(
        ITypeSymbol type,
        out int size,
        out int alignment,
        out string reason)
    {
        if (symbols.IsCudaInt32Type(type))
        {
            size = alignment = sizeof(int);
            reason = string.Empty;
            return true;
        }
        if (type is IPointerTypeSymbol)
        {
            size = alignment = PointerSize;
            reason = string.Empty;
            return true;
        }
        if (type is INamedTypeSymbol { TypeKind: TypeKind.Enum } enumeration &&
            enumeration.EnumUnderlyingType is not null)
        {
            return TryGetTypeLayout(enumeration.EnumUnderlyingType, out size, out alignment, out reason);
        }

        (size, alignment) = type.SpecialType switch
        {
            SpecialType.System_Boolean or
            SpecialType.System_SByte or
            SpecialType.System_Byte => (sizeof(byte), sizeof(byte)),
            SpecialType.System_Int16 or
            SpecialType.System_UInt16 or
            SpecialType.System_Char => (sizeof(char), sizeof(char)),
            SpecialType.System_Int32 or
            SpecialType.System_UInt32 or
            SpecialType.System_Single => (sizeof(float), sizeof(float)),
            SpecialType.System_Int64 or
            SpecialType.System_UInt64 or
            SpecialType.System_Double => (sizeof(double), sizeof(double)),
            _ => (0, 0)
        };
        if (size != 0)
        {
            reason = string.Empty;
            return true;
        }

        if (type is INamedTypeSymbol named &&
            structures.TryGetValue(named, out var nested) &&
            TryGetLayout(nested, out var nestedLayout, out reason))
        {
            size = nestedLayout.Size;
            alignment = nestedLayout.Alignment;
            return true;
        }

        size = alignment = 0;
        reason = "uses an unsupported field type";
        return false;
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
}
