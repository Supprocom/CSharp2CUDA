using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Translations/CudaDeviceBoundaryTranslationTests.txt holds the C# of every case and the CUDA it must produce.
public sealed class CudaDeviceBoundaryTranslationTests
{
    private const string Pairs = nameof(CudaDeviceBoundaryTranslationTests);

    private static readonly (string Name, string Source)[] Cases =
    [
        ("mapped_ring_with_volatile_access_and_system_fences", MappedRingSource),
        ("global_timer_readings", GlobalTimerSource),
        ("inline_array_layout", InlineArraySource),
        ("external_device_function_and_fixed_pointer_storage", ExternalDeviceConsumerSource),
    ];

    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (var item in Cases)
            data.Add(item.Name);
        return data;
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void TranslatesToTheExpectedCuda(string name)
    {
        var source = Cases.Single(item => string.Equals(item.Name, name, StringComparison.Ordinal)).Source;

        CudaTranslationPairs.AssertPair(Pairs, name, source, CudaTestCompiler.Transpile(source));
    }

    [Fact]
    public void EveryTranslationPairIsUsed() =>
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, Cases.Select(static item => item.Name));

    [Fact]
    public void TranspileAcceptsFixedPointerStorageAtExternalDeviceBoundary()
    {
        var result = CudaTestCompiler.Transpile(
            ExternalDeviceConsumerSource,
            path: "ExternalDeviceConsumerModule.cs");

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("_storage[3]", result.Source, StringComparison.Ordinal);
        Assert.Contains("external_operation_dispatch", result.Source, StringComparison.Ordinal);
    }

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));

    private const string MappedRingSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class MappedRingModule
        {
            [CudaGlobal(Name = "mapped_ring")]
            private static void Run(byte* mapped)
            {
                for (int sequence = 1; sequence <= 8; sequence++)
                {
                    int slot = (sequence - 1) % 2;
                    int slotOffset = slot * 32;
                    while (Cuda.VolatileLoadInt32(mapped, (ulong)slotOffset) != 0)
                        Cuda.NanoSleep(128u);
                    while (Cuda.VolatileLoad((ulong*)(mapped + 64)) < (ulong)(sequence - 1))
                        Cuda.NanoSleep(128u);

                    Cuda.VolatileStoreUInt64(mapped, (ulong)(slotOffset + 8), (ulong)sequence);
                    Cuda.VolatileStore((int*)(mapped + slotOffset + 16), sequence * 10);
                    Cuda.VolatileStoreInt32(mapped, (ulong)(slotOffset + 20), sequence);
                    Cuda.ThreadFenceSystem();
                    Cuda.VolatileStore((int*)(mapped + slotOffset), 1);
                    Cuda.ThreadFenceSystem();
                }

                while (Cuda.VolatileLoad((ulong*)(mapped + 64)) < 8UL)
                    Cuda.NanoSleep(128u);
                Cuda.VolatileStore((ulong*)(mapped + 80), 8UL);
                Cuda.ThreadFenceSystem();
                Cuda.VolatileStoreInt32(mapped, 72UL, 1);
                Cuda.ThreadFenceSystem();
            }
        }
        """;

    private const string GlobalTimerSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class GlobalTimerModule
        {
            [CudaGlobal(Name = "global_timer_order")]
            private static void Run(ulong* output)
            {
                for (int index = 0; index < 8; index++)
                {
                    output[index] = Cuda.GlobalTimer();
                    Cuda.NanoSleep(1000u);
                }
            }
        }
        """;

    private const string InlineArraySource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class InlineArrayModule
        {
            public struct InlineElement
            {
                public int code;
                public ulong value;
            }

            public struct InlinePayload
            {
                public byte prefix;

                [CudaInlineArray(3)]
                public int* input_kinds;

                [CudaInlineArray(3)]
                public int* operands;

                [CudaInlineArray(3)]
                public int* operand_kinds;

                [CudaInlineArray(5)]
                public InlineElement* nodes;

                [CudaInlineArray(4)]
                public ulong* runtime_invalid_by_operation;

                public int suffix;
            }

            public struct InlineAlignmentProbe
            {
                public byte prefix;
                public InlinePayload payload;
            }

            [CudaGlobal(Name = "generated_inline_array_abi")]
            private static void Run(byte* storage, ulong* output)
            {
                InlineAlignmentProbe* probe = (InlineAlignmentProbe*)storage;
                InlinePayload* value = &probe->payload;
                ulong address = (ulong)value;
                output[0] = (ulong)(value + 1) - address;
                output[1] = (ulong)&probe->payload - (ulong)probe;
                output[2] = (ulong)&value->input_kinds[0] - address;
                output[3] = (ulong)&value->operands[0] - address;
                output[4] = (ulong)&value->operand_kinds[0] - address;
                output[5] = (ulong)&value->nodes[0] - address;
                output[6] = (ulong)&value->runtime_invalid_by_operation[0] - address;
                output[7] = (ulong)&value->suffix - address;
                output[8] = (ulong)(&value->nodes[1] + 1) - (ulong)&value->nodes[1];
                output[9] = (ulong)&value->nodes[1].value - (ulong)&value->nodes[1];

                value->input_kinds[2] = 17;
                value->operand_kinds[1] = 23;
                value->runtime_invalid_by_operation[3] = 29UL;
                int* primitive = value->operands;
                primitive[2] = 31;
                InlineElement* structures = value->nodes;
                structures[4].code = 37;
                structures[4].value = 41UL;
                output[10] = (ulong)value->input_kinds[2];
                output[11] = (ulong)value->operand_kinds[1];
                output[12] = value->runtime_invalid_by_operation[3];
                output[13] = (ulong)primitive[2];
                output[14] = (ulong)structures[4].code;
                output[15] = structures[4].value;
            }
        }
        """;

    private const string ExternalDeviceConsumerSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ExternalDeviceConsumerModule
        {
            public struct DispatchSlot
            {
                public double scalar_value;
                public ulong data_pointer;
                public ulong scratch_pointer;
                public int boolean_value;
                public int valid;
                public int rows;
                public int columns;
                public int count;
                public int capacity;
            }

            [CudaExternalDevice(Name = "external_operation_dispatch")]
            private static void Dispatch(
                int family,
                int opcode,
                [CudaReadOnly] DispatchSlot** inputs,
                int input_count,
                DispatchSlot* output) => throw new NotSupportedException();

            [CudaGlobal(Name = "external_device_consumer")]
            private static void Run(double* output)
            {
                DispatchSlot* slots = stackalloc DispatchSlot[3];
                slots[0].scalar_value = 1.5;
                slots[1].scalar_value = 2.25;
                DispatchSlot** inputs = stackalloc DispatchSlot*[2];
                inputs[0] = &slots[0];
                inputs[1] = &slots[1];
                Dispatch(3, 5, inputs, 2, &slots[2]);
                output[0] = slots[2].scalar_value;
                output[1] = (double)slots[2].valid;
            }
        }
        """;
}
