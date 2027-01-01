using Microsoft.CodeAnalysis;
using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMaintenanceContractsTests
{
    [Fact]
    public void TranspileEmitsVolatileMappedMemoryAndGlobalTimer()
    {
        var cuda = Translate("""
            using System.Threading;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class MappedModule
            {
                [CudaGlobal(Name = "mapped_contracts")]
                private static void Run(
                    byte* mapped,
                    int* typedInt,
                    ulong* typedUInt64,
                    ulong* output)
                {
                    int first = Volatile.Read(ref *typedInt);
                    ulong second = Volatile.Read(ref *typedUInt64);
                    int third = Volatile.Read(ref *(int*)(mapped + 4UL));
                    ulong fourth = Volatile.Read(ref *(ulong*)(mapped + 8UL));
                    Volatile.Write(ref *typedInt, first);
                    Volatile.Write(ref *typedUInt64, second);
                    Volatile.Write(ref *(int*)(mapped + 16UL), third);
                    Volatile.Write(ref *(ulong*)(mapped + 24UL), fourth);
                    output[0] = Cuda.GlobalTimer();
                }
            }
            """);
        AssertContains(
            cuda,
            "(int volatile*)(",
            "(unsigned long long volatile*)(",
            "= (int)(third)",
            "= (unsigned long long)(fourth)",
            "asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(value));",
            "csharp2cuda_global_timer()");
        Assert.DoesNotContain("atomicAdd", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileEmitsPrimitiveAndStructureInlineArrays()
    {
        var cuda = Translate("""
            using System.Runtime.CompilerServices;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class InlineArrayModule
            {
                public struct ResearchEvolutionNode
                {
                    public int operation;
                    public ulong cost;
                }

                [InlineArray(5)]
                public struct ResearchEvolutionNodeArray
                {
                    public ResearchEvolutionNode nodes;
                }

                public struct ResearchEvolutionOperation
                {
                    public fixed int input_kinds[3];
                }

                public struct ResearchEvolutionEntry
                {
                    public fixed int operands[3];

                    public fixed int operand_kinds[3];

                    public ResearchEvolutionNodeArray nodes;
                }

                public struct ResearchEvolutionState
                {
                    public fixed ulong runtime_invalid_by_operation[4];
                }

                [CudaGlobal(Name = "inline_arrays")]
                private static void Run(ResearchEvolutionEntry* entry, int* output)
                {
                    entry->operands[1] = 7;
                    entry->nodes[2].operation = 11;
                    int* operands = entry->operands;
                    output[0] = operands[1] + entry->nodes[2].operation;
                }
            }
            """);
        AssertContains(
            cuda,
            "int input_kinds[3];",
            "int operands[3];",
            "int operand_kinds[3];",
            "ResearchEvolutionNode nodes[5];",
            "unsigned long long runtime_invalid_by_operation[4];",
            "int* operands",
            "ResearchEvolutionNodeArray nodes;",
            "(entry)->operands");
        Assert.DoesNotContain("(entry).operands", cuda, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("public nint values;")]
    [InlineData("public nuint values;")]
    [InlineData("public System.Guid values;")]
    [InlineData("public decimal values;")]
    public void TranspileRejectsInvalidInlineArrays(string field)
    {
        AssertOnlyInlineArrayDiagnostic(CudaTestCompiler.Transpile($$"""
            using System.Runtime.CompilerServices;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class InvalidInlineArrayModule
            {
                [InlineArray(3)]
                public struct InvalidStorage
                {
                    {{field}}
                }

                [CudaGlobal]
                private static void Run()
                {
                }
            }
            """));
    }

    [Fact]
    public void TranspileRejectsAnExternalStructureInlineArray()
    {
        AssertOnlyInlineArrayDiagnostic(CudaTestCompiler.Transpile("""
            using System.Runtime.CompilerServices;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class InvalidInlineArrayModule
            {
                [CudaExternal]
                public struct NativeValue
                {
                }

                [InlineArray(3)]
                public struct InvalidStorage
                {
                    public NativeValue values;
                }

                [CudaGlobal]
                private static void Run()
                {
                }
            }
            """));
    }

    [Fact]
    public void TranspileAcceptsSupportedInlineArrayElementTypes()
    {
        var cuda = Translate("""
            using System.Runtime.CompilerServices;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class InlineArrayBoundaryModule
            {
                public struct Element
                {
                    public int value;
                }

                [InlineArray(2)]
                public struct ElementArray
                {
                    public Element structureValues;
                }

                public struct SupportedStorage
                {
                    public fixed bool booleans[2];
                    public fixed sbyte signedBytes[2];
                    public fixed byte bytes[2];
                    public fixed short int16Values[2];
                    public fixed ushort uint16Values[2];
                    public fixed char charValues[2];
                    public fixed int int32Values[2];
                    public fixed uint uint32Values[2];
                    public fixed long int64Values[2];
                    public fixed ulong uint64Values[2];
                    public fixed float singleValues[2];
                    public fixed double doubleValues[2];
                    public ElementArray structureArray;
                }

                [CudaGlobal]
                private static void Run(SupportedStorage* storage)
                {
                }
            }
            """);
        AssertContains(
            cuda,
            "bool booleans[2];",
            "signed char signedBytes[2];",
            "unsigned char bytes[2];",
            "short int16Values[2];",
            "unsigned short uint16Values[2];",
            "unsigned short charValues[2];",
            "int int32Values[2];",
            "unsigned int uint32Values[2];",
            "long long int64Values[2];",
            "unsigned long long uint64Values[2];",
            "float singleValues[2];",
            "double doubleValues[2];",
            "Element structureValues[2];");
    }

    [Fact]
    public void TranspileEmitsExternalDevicePrototypeWithoutBody()
    {
        var cuda = Translate("""
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class DispatchModule
            {
                public struct DispatchSlot
                {
                    public double scalar_value;
                    public int valid;
                }

                [CudaExternalDevice(Name = "external_operation_dispatch")]
                private static void Dispatch(
                    int family,
                    int opcode,
                    [CudaReadOnly] DispatchSlot** inputs,
                    int inputCount,
                    DispatchSlot* output) => throw new NotSupportedException();

                [CudaGlobal(Name = "dispatch_consumer")]
                private static void Run(DispatchSlot** inputs, DispatchSlot* output)
                {
                    Dispatch(1, 2, inputs, 1, output);
                }
            }
            """);
        Assert.Contains(
            "__device__ void external_operation_dispatch(\n" +
            "    int family,\n" +
            "    int opcode,\n" +
            "    const DispatchSlot* const* inputs,\n" +
            "    int inputCount,\n" +
            "    DispatchSlot* output);",
            cuda,
            StringComparison.Ordinal);
        Assert.DoesNotContain("NotSupportedException", cuda, StringComparison.Ordinal);
        Assert.Equal(
            1,
            cuda.Split(
                "__device__ void external_operation_dispatch(",
                StringSplitOptions.None).Length - 1);
    }

    [Fact]
    public void ManagedDeviceOnlyMaintenanceContractsRejectExecution()
    {
        Assert.Throws<InvalidOperationException>(() => Cuda.GlobalTimer());
    }

    [Fact]
    public void PublicApiDoesNotRestoreRawSourceOrTranslationUnitContracts()
    {
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var rawSourceOverload = typeof(CudaTranspiler).GetMethods()
            .Where(method => string.Equals(method.Name, nameof(CudaTranspiler.Transpile), StringComparison.Ordinal))
            .SingleOrDefault(method => method.GetParameters().FirstOrDefault()?.ParameterType ==
                typeof(string));
#pragma warning restore HLQ005

        Assert.Null(rawSourceOverload);
        Assert.Null(typeof(CudaTranspiler).Assembly.GetType(
            "Supprocom.CSharp2CUDA.CudaTranslationUnitAttribute"));
    }

    private static void AssertOnlyInlineArrayDiagnostic(CudaTranspilationResult result)
    {
        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var diagnostic = Assert.Single(result.Diagnostics.Where(static diagnostic =>
            diagnostic.Severity == DiagnosticSeverity.Error));
#pragma warning restore HLQ005
        Assert.Equal("CS2CUDA041", diagnostic.Id);
    }
}
