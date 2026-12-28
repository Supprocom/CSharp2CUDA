using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.BclSources;
using Supprocom.CSharp2CUDA.MarkedMethods;
using Xunit;
using static Supprocom.CSharp2CUDA.BclSources.BclSourceCatalog;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodDictionaryAndBclTests
{
    private static readonly string[] AllRefusedMathMethods =
    [
        "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atan2", "Atanh",
        "Cbrt", "Cos", "Cosh", "Exp", "Log", "Log10", "Log2",
        "Pow", "Sin", "Sinh", "Tan", "Tanh"
    ];

    private static readonly string[] ArrayMethodNames =
    [
        "Sort", "BinarySearch", "Reverse", "IndexOf", "LastIndexOf",
        "Copy", "Fill", "Clear", "Resize", "Exists", "FindIndex"
    ];

    private static readonly string[] FloatHelperNames =
    [
        "IsNaN", "IsInfinity", "IsPositiveInfinity", "IsNegativeInfinity",
        "IsFinite", "IsNormal", "IsSubnormal", "IsNegative",
        "CopySign", "ScaleB", "BitIncrement", "BitDecrement",
        "ILogB", "FusedMultiplyAdd", "MaxMagnitude", "MinMagnitude"
    ];

    private static readonly string[] BitOperationsMethodNames =
    [
        "PopCount", "LeadingZeroCount", "TrailingZeroCount",
        "RotateLeft", "RotateRight", "Log2", "IsPow2", "RoundUpToPowerOf2"
    ];

    private static readonly BclHelperGroup[] ArraySortAndSearchGroups =
    [
        BclHelperGroup.ArraySort,
        BclHelperGroup.ArraySearch,
        BclHelperGroup.ArrayMutation,
        BclHelperGroup.ArrayResize
    ];

    private static readonly BclHelperGroup[] MathAndFloatGroups =
    [
        BclHelperGroup.FloatPredicates,
        BclHelperGroup.FloatBitOps,
        BclHelperGroup.FloatScaleB,
        BclHelperGroup.FloatILogB,
        BclHelperGroup.FloatMagnitude,
        BclHelperGroup.BitOperations,
        BclHelperGroup.MathInteger
    ];

    [Fact]
    public void MitLicenseNoticeContainsFoundationCopyrightAndOptionalAttributions()
    {
        var baseNotice = DotNetMitLicenseNotice.FormatCompleteNotice(includesScaleB: false, includesILogB: false);
        Assert.Contains("The MIT License (MIT)", baseNotice, StringComparison.Ordinal);
        Assert.Contains("Copyright (c) .NET Foundation and Contributors", baseNotice, StringComparison.Ordinal);
        Assert.DoesNotContain("Rich Felker", baseNotice, StringComparison.Ordinal);
        Assert.DoesNotContain("Advanced Micro Devices", baseNotice, StringComparison.Ordinal);

        var fullNotice = DotNetMitLicenseNotice.FormatCompleteNotice(includesScaleB: true, includesILogB: true, "\r\n");
        Assert.Contains("Copyright (c) 2005-2020 Rich Felker, et al.", fullNotice, StringComparison.Ordinal);
        Assert.Contains("Copyright (C) 2008-2022 Advanced Micro Devices, Inc.", fullNotice, StringComparison.Ordinal);
        Assert.Contains("Redistribution and use in source and binary forms, with or without modification,", fullNotice, StringComparison.Ordinal);
        Assert.Contains("THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS", fullNotice, StringComparison.Ordinal);
        Assert.Contains("\r\n", fullNotice, StringComparison.Ordinal);

        var section = DotNetMitLicenseNotice.FormatSectionHeader("Array.Sort");
        Assert.Contains("// Component: Array.Sort", section, StringComparison.Ordinal);
        Assert.Contains("Copyright (c) .NET Foundation and Contributors", section, StringComparison.Ordinal);
    }

    [Fact]
    public void BclCatalogRefusesAllNonBitExactMathAndMathFMethods()
    {
        foreach (var methodName in AllRefusedMathMethods)
        {
            AssertRefusedMathEntry("System.Math", methodName, "Math");
            AssertRefusedMathEntry("System.MathF", methodName, "MathF");
        }

        Assert.False(IsRefusedNonBitExactMath("System.Math", "Sqrt"));
        Assert.False(IsRefusedNonBitExactMath("System.Math", "Floor"));
        Assert.False(IsRefusedNonBitExactMath("System.Math", "Ceiling"));
        Assert.False(IsRefusedNonBitExactMath("System.Math", "FusedMultiplyAdd"));
        Assert.False(IsRefusedNonBitExactMath("System.MathF", "Sqrt"));
    }

    [Fact]
    public void BclCatalogRecognizesArrayAndBitOperationsMethods()
    {
        foreach (var name in ArrayMethodNames)
        {
            Assert.True(TryResolve("System.Array", name, out var entry));
            Assert.NotNull(entry);
            Assert.Equal(BclResolutionKind.TranspiledBclHelper, entry.ResolutionKind);
            Assert.True(entry.RequiresMitNotice);
            Assert.True(entry.UsesError);
            Assert.Equal(string.Equals(name, "Resize", StringComparison.Ordinal), entry.RequiresMemoryArena);
        }

        foreach (var name in BitOperationsMethodNames)
        {
            Assert.True(TryResolve("System.Numerics.BitOperations", name, out var bitEntry));
            Assert.NotNull(bitEntry);
            Assert.Equal(BclHelperGroup.BitOperations, bitEntry.HelperGroup);
        }
    }

    [Fact]
    public void BclCatalogRecognizesFloatAndExactMathMethods()
    {
        foreach (var name in FloatHelperNames)
        {
            Assert.True(TryResolve("System.Double", name, out var dEntry));
            Assert.NotNull(dEntry);
            Assert.NotEqual(BclResolutionKind.RefusedNonBitExact, dEntry.ResolutionKind);
            Assert.True(TryResolve("System.Single", name, out var fEntry));
            Assert.NotNull(fEntry);
            Assert.NotEqual(BclResolutionKind.RefusedNonBitExact, fEntry.ResolutionKind);
        }

        Assert.True(TryResolve("System.Math", "DivRem", out var divRem));
        Assert.NotNull(divRem);
        Assert.Equal("csharp2cuda_math_divrem", divRem.CudaHelperName);
        Assert.True(TryResolve("System.Math", "Clamp", out var clamp));
        Assert.NotNull(clamp);
        Assert.Equal("csharp2cuda_math_clamp", clamp.CudaHelperName);
        Assert.True(TryResolve("System.Math", "BigMul", out var bigMul));
        Assert.NotNull(bigMul);
        Assert.Equal("csharp2cuda_math_bigmul", bigMul.CudaHelperName);
    }

    [Fact]
    public void BclCatalogResolvesRoslynSymbolsAndFoldsHardwareAccelerationQueriesToFalse()
    {
        const string source = """
            using System;
            using System.Numerics;
            using System.Runtime.Intrinsics.Arm;
            using System.Runtime.Intrinsics.X86;
            public static class Probe
            {
                public static bool Check(double x, int[] a, uint u)
                {
                    Array.Sort(a);
                    _ = double.IsPositiveInfinity(x);
                    _ = Math.Exp(x);
                    _ = MathF.Sin((float)x);
                    _ = BitOperations.PopCount(u);
                    return Vector.IsHardwareAccelerated || Avx2.IsSupported || Sse2.IsSupported || AdvSimd.IsSupported;
                }
            }
            """;

        var compilation = CudaTestCompiler.CreateCompilation(source);
        var tree = compilation.SyntaxTrees[0];
        var model = compilation.GetSemanticModel(tree);
        var root = tree.GetRoot();

        AssertMethodSymbolResolution(root, model, "Sort", BclResolutionKind.TranspiledBclHelper);
        AssertMethodSymbolResolution(root, model, "IsPositiveInfinity", BclResolutionKind.ExactCudaHelper);
        AssertMethodSymbolResolution(root, model, "Exp", BclResolutionKind.RefusedNonBitExact);
        AssertMethodSymbolResolution(root, model, "Sin", BclResolutionKind.RefusedNonBitExact);
        AssertMethodSymbolResolution(root, model, "PopCount", BclResolutionKind.ExactCudaHelper);

        var foldedCount = 0;
        foreach (var access in root.DescendantNodes().OfType<MemberAccessExpressionSyntax>())
        {
            if (model.GetSymbolInfo(access).Symbol is not IPropertySymbol prop)
                continue;
            Assert.True(TryFoldHardwareAccelerationQuery(prop, out var folded));
            Assert.False(folded);
            foldedCount++;
        }

        Assert.Equal(4, foldedCount);
    }

    [Fact]
    public void ArrayHelperEmissionIncludesExactDotNetIntroSortBinarySearchAndSingleComparer()
    {
        var cuda = GetAllRequiredHelperSources(ArraySortAndSearchGroups);

        Assert.Contains("Copyright (c) .NET Foundation and Contributors", cuda, StringComparison.Ordinal);
        Assert.Contains("partition_size <= 16", cuda, StringComparison.Ordinal);
        Assert.Contains("2 * (csharp2cuda_array_log2_u32((unsigned int)length) + 1)", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_array_heap_sort", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_array_pick_pivot_and_partition", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_array_binary_search", cuda, StringComparison.Ordinal);
        Assert.Contains("return ~lo;", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_array_resize", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_empty_array_sentinel", cuda, StringComparison.Ordinal);
        Assert.Contains("if (new_size == 0)", cuda, StringComparison.Ordinal);
        Assert.Contains("if (next == nullptr) return;", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<T>(memory, memory_length, memory_used", cuda, StringComparison.Ordinal);
        Assert.Contains("if (isnan(a)) return isnan(b) ? 0 : -1;", cuda, StringComparison.Ordinal);

        var firstComparer = cuda.IndexOf("struct csharp2cuda_default_comparer<double>", StringComparison.Ordinal);
        var secondComparer = cuda.IndexOf("struct csharp2cuda_default_comparer<double>", firstComparer + 1, StringComparison.Ordinal);
        Assert.True(firstComparer >= 0);
        Assert.Equal(-1, secondComparer);
    }

    [Fact]
    public void FloatBitOperationsAndMathHelpersIncludeExactBitwiseAndMitAttributions()
    {
        var cuda = GetAllRequiredHelperSources(MathAndFloatGroups);

        Assert.Contains("Copyright (c) .NET Foundation and Contributors", cuda, StringComparison.Ordinal);
        Assert.Contains("Rich Felker", cuda, StringComparison.Ordinal);
        Assert.Contains("Advanced Micro Devices", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_is_positive_infinity", cuda, StringComparison.Ordinal);
        Assert.Contains("0x7FF0000000000000ull", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_bit_increment", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_bit_decrement", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_max_magnitude", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_bitop_popcount", cuda, StringComparison.Ordinal);
        Assert.Contains("__popcll(value)", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_bitop_round_up_pow2", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_math_divrem_i32", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_math_bigmul_u64", cuda, StringComparison.Ordinal);
        Assert.Contains("__umul64hi(a, b)", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void DictionaryAndHashSetHelpersEmitPrimeBucketsInsertionOrderAndErrorPaths()
    {
        var cuda = MarkedDictionaryHelpers.EmitRequestedHelpers(includeDictionary: true, includeHashSet: true);

        Assert.Contains("Copyright (c) .NET Foundation and Contributors", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_hash_primes[72]", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_hash_expand_prime", cuda, StringComparison.Ordinal);
        Assert.Contains("(unsigned int)old_size * 2u", cuda, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_dict", cuda, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_hashset", cuda, StringComparison.Ordinal);
        Assert.Contains("-3 - dict->free_list", cuda, StringComparison.Ordinal);
        Assert.Contains("dict->entries[i].next >= -1", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_dict_add", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_throw(error, dup_code);", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_dict_get", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_throw(error, not_found_code);", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_dict_next_live_index", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_hashset_next_live_index", cuda, StringComparison.Ordinal);

        var firstPrimeTable = cuda.IndexOf("csharp2cuda_hash_primes[72]", StringComparison.Ordinal);
        var secondPrimeTable = cuda.IndexOf("csharp2cuda_hash_primes[72]", firstPrimeTable + 1, StringComparison.Ordinal);
        Assert.True(firstPrimeTable >= 0);
        Assert.Equal(-1, secondPrimeTable);
    }

    [Fact]
    public void DictionaryPrimesAndFloatDoubleAndStringHashingMatchDeterministicRules()
    {
        Assert.Equal(3, MarkedDictionaryHelpers.GetPrime(0));
        Assert.Equal(3, MarkedDictionaryHelpers.GetPrime(3));
        Assert.Equal(7, MarkedDictionaryHelpers.GetPrime(4));
        Assert.Equal(7, MarkedDictionaryHelpers.ExpandPrime(3));
        Assert.Equal(17, MarkedDictionaryHelpers.ExpandPrime(7));
        Assert.Equal(37, MarkedDictionaryHelpers.ExpandPrime(17));

        Assert.Equal(MarkedDictionaryHelpers.HashSingle(+0.0f), MarkedDictionaryHelpers.HashSingle(-0.0f));
        Assert.Equal(0u, MarkedDictionaryHelpers.HashSingle(-0.0f));
        Assert.Equal(MarkedDictionaryHelpers.HashDouble(+0.0), MarkedDictionaryHelpers.HashDouble(-0.0));
        Assert.Equal(0u, MarkedDictionaryHelpers.HashDouble(-0.0));

        var nanF1 = BitConverter.UInt32BitsToSingle(0x7FC00001u);
        var nanF2 = BitConverter.UInt32BitsToSingle(0xFFC01234u);
        Assert.Equal(MarkedDictionaryHelpers.HashSingle(nanF1), MarkedDictionaryHelpers.HashSingle(nanF2));
        Assert.Equal(0x7F800000u, MarkedDictionaryHelpers.HashSingle(nanF1));

        var nanD1 = BitConverter.UInt64BitsToDouble(0x7FF8000000000001ul);
        var nanD2 = BitConverter.UInt64BitsToDouble(0xFFF8123456789ABCul);
        Assert.Equal(MarkedDictionaryHelpers.HashDouble(nanD1), MarkedDictionaryHelpers.HashDouble(nanD2));
        Assert.Equal(0x7FF00000u, MarkedDictionaryHelpers.HashDouble(nanD1));

        var h1 = MarkedDictionaryHelpers.HashUtf16FixedSeed("alpha");
        var h2 = MarkedDictionaryHelpers.HashUtf16FixedSeed("alpha");
        var h3 = MarkedDictionaryHelpers.HashUtf16FixedSeed("beta");
        var hEmpty = MarkedDictionaryHelpers.HashUtf16FixedSeed(ReadOnlySpan<char>.Empty);
        Assert.Equal(h1, h2);
        Assert.NotEqual(h1, h3);
        Assert.NotEqual(h1, hEmpty);
    }

    private static void AssertRefusedMathEntry(string typeName, string methodName, string shortType)
    {
        Assert.True(IsRefusedNonBitExactMath(typeName, methodName));
        Assert.True(TryResolve(typeName, methodName, out var entry));
        Assert.NotNull(entry);
        Assert.Equal(BclResolutionKind.RefusedNonBitExact, entry.ResolutionKind);
        Assert.Contains($"{shortType}.{methodName}", entry.RefusalReason, StringComparison.Ordinal);
        Assert.Contains("Supprocom.CSharp2CUDA.Functions", entry.RefusalSuggestion, StringComparison.Ordinal);
    }

    private static void AssertMethodSymbolResolution(
        SyntaxNode root,
        SemanticModel model,
        string methodName,
        BclResolutionKind expectedKind)
    {
        IMethodSymbol? found = null;
        foreach (var invocation in root.DescendantNodes().OfType<InvocationExpressionSyntax>())
        {
            if (model.GetSymbolInfo(invocation).Symbol is IMethodSymbol symbol &&
                string.Equals(symbol.Name, methodName, StringComparison.Ordinal))
            {
                found = symbol;
                break;
            }
        }

        Assert.NotNull(found);
        Assert.True(TryResolve(found, out var entry));
        Assert.NotNull(entry);
        Assert.Equal(expectedKind, entry.ResolutionKind);
    }
}
