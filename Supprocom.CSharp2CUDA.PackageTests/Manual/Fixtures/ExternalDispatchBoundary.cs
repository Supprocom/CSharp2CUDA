using System;
using System.Runtime.CompilerServices;
using System.Threading;
using Supprocom.CSharp2CUDA;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

[TranspileToCUDA]
internal static unsafe class ExternalDispatchBoundaryCudaModule
{
    public struct GpuValueType
    {
        public int kind;
        public int rows;
        public int columns;
    }

    public struct Hash128
    {
        public ulong first;
        public ulong second;
    }

    public struct Terminal
    {
        public GpuValueType type;
        public int maximum_lookback;
        public int flags;
        public int reserved;
        public Hash128 structural;
    }

    public struct Operation
    {
        public int family;
        public int opcode;
        public int arity;
        public int temporal;
        public int type_rule;
        public int requires_row_count;
        public int contract_index;
        public int reserved;
        public int output_kind;

        public fixed int input_kinds[3];

        public ulong cost;
        public Hash128 structural;
    }

    public struct OperationNode
    {
        public int operation;
        public int arity;

        public fixed int operands[3];

        public fixed int operand_kinds[3];

        public fixed ulong constant_bands[3];

        public int temporal;
        public int maximum_lookback;
        public GpuValueType type;
        public int alias_of;
        public int payload_slot;
        public int reserved;
        public ulong cost;
        public int wave_owner;
        public int wave_flags;
    }

    [InlineArray(32)]
    public struct OperationNodeArray
    {
        public OperationNode nodes;
    }

    public struct OperationEntry
    {
        public int status;
        public int reserved;
        public int reserved_age;
        public int operation_count;
        public int maximum_lookback;
        public int quality_cell;
        public double quality;
        public double aggregate_quality;
        public double lower_era_quality;
        public double median_era_quality;
        public double confidence_interval_lower;
        public double confidence_interval_upper;
        public ulong deterministic_cost;
        public ulong proposal_cursor;
        public Hash128 structural;
        public Hash128 semantic;
        public int eligible_count;
        public int active_count;
        public int inactive_count;
        public int positive_count;
        public int active_positive_count;
        public int finite_era_count;
        public int orientation;
        public int feasible;
        public int dispatched_operation_count;
        public int avoided_operation_count;

        public OperationNodeArray nodes;
    }

    public struct SearchState
    {
        public ulong schedule_cell_cursor;
        public ulong evaluated_trial_count;
        public ulong cycle_count;
        public ulong operation_dispatch_count;
        public ulong avoided_operation_count;
        public ulong objective_evaluation_count;
        public ulong static_rejection_count;
        public ulong semantic_duplicate_count;
        public ulong objective_rejection_count;
        public ulong runtime_invalid_count;
        public int pareto_count;
        public int quality_count;
        public ulong skipped_schedule_cell_count;
        public ulong schedule_formula_rank;

        public fixed ulong runtime_invalid_by_operation[7];

        public ulong runtime_invalid_without_operation;
    }

    public struct SearchControl
    {
        public int active_bank;
        public int failure_code;
        public int barrier_count;
        public int barrier_phase;
        public int stop_at_boundary;
        public ulong schedule_clocks;
    }

    public struct MappedCheckpointHeader
    {
        public int ready;
        public int byte_count;
        public ulong sequence;
        public ulong valid_formula_count;
        public ulong checkpoint_interval_nanoseconds;
    }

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

    [CudaDevice(Name = "read_global_timestamp")]
    private static ulong TimestampNanoseconds()
    {
        return Cuda.GlobalTimer();
    }

    [CudaGlobal(Name = "external_dispatch_boundary")]
    private static void Run(
        byte* arena,
        byte* layered_arena,
        byte* mapped,
        int wave_count,
        int lane_count,
        int injected_failure_wave,
        int injected_failure_stage,
        int persistent_mode,
        int checkpoint_slot_count,
        int checkpoint_payload_bytes,
        int checkpoint_slot_stride)
    {
        Operation* operations = (Operation*)(arena + 128);
        OperationEntry* entries = (OperationEntry*)(arena + 512);
        SearchState* state = (SearchState*)(arena + 4096);
        SearchControl* control = (SearchControl*)(arena + 8192);
        ref int sharedStatus = ref shared<int>("shared_status");
        Span<int> sharedValues = sharedArray<int>("shared_values", 3);
        Span<byte> dynamicStorage = sharedDynamic<byte>();
        DispatchSlot* slots = stackalloc DispatchSlot[3];
        DispatchSlot** dispatchInputs = stackalloc DispatchSlot*[2];
        sharedValues[0] = operations[0].input_kinds[0];
        entries[0].nodes[0].operands[0] = sharedValues[0];
        state->runtime_invalid_by_operation[0] = 0UL;
        sharedStatus = dynamicStorage.Length == 0 || layered_arena == null ? 1 : 0;
        slots[0].scalar_value = (double)wave_count;
        slots[1].scalar_value = (double)lane_count;
        dispatchInputs[0] = &slots[0];
        dispatchInputs[1] = &slots[1];
        Dispatch(1, 2, dispatchInputs, 2, &slots[2]);

        if (persistent_mode != 0)
        {
            int writerFailure = Volatile.Read(ref *(int*)(mapped + 12UL));
            int stopRequested = Volatile.Read(ref *(int*)mapped);
            control->stop_at_boundary = stopRequested != 0 ? 1 : 0;
            if (writerFailure != 0)
                control->failure_code = 401;
            if (control->stop_at_boundary != 0)
            {
                ulong persistedSequence = Volatile.Read(ref *(ulong*)(mapped + 16UL));
                writerFailure = Volatile.Read(ref *(int*)(mapped + 12UL));
                while (persistedSequence < state->cycle_count && writerFailure == 0)
                {
                    __nanosleep(128u);
                    persistedSequence = Volatile.Read(ref *(ulong*)(mapped + 16UL));
                    writerFailure = Volatile.Read(ref *(int*)(mapped + 12UL));
                }
            }
        }

        control->schedule_clocks = TimestampNanoseconds();
        if ((int)blockIdx.x == 0 && (int)threadIdx.x == 0)
        {
            Volatile.Write(ref *(int*)(mapped + 8UL), control->failure_code + sharedStatus);
            __threadfence_system();
            Volatile.Write(ref *(int*)(mapped + 4), 1);
            __threadfence_system();
        }
    }
}

namespace Supprocom.CSharp2CUDA.Functions
{
    [AttributeUsage(AttributeTargets.All)]
    internal sealed class CudaNameAttribute(string name) : Attribute
    {
        public string Name { get; } = name;
    }

    [CudaName("uint3")]
    internal struct uint3(uint x, uint y, uint z)
    {
        public uint x = x;
        public uint y = y;
        public uint z = z;
    }

    internal static class CudaCalls
    {
        [CudaName("threadIdx")]
        public static uint3 threadIdx => throw new NotSupportedException();

        [CudaName("blockIdx")]
        public static uint3 blockIdx => throw new NotSupportedException();

        [CudaName("__nanosleep")]
        public static void __nanosleep(uint ns) => throw new NotSupportedException();

        [CudaName("__threadfence_system")]
        public static void __threadfence_system() => throw new NotSupportedException();

        [CudaName("__shared__")]
        public static ref T shared<T>(string name) where T : unmanaged =>
            throw new NotSupportedException();

        [CudaName("__shared__")]
        public static Span<T> sharedArray<T>(string name, int length) where T : unmanaged =>
            throw new NotSupportedException();

        [CudaName("extern __shared__")]
        public static Span<T> sharedDynamic<T>() where T : unmanaged =>
            throw new NotSupportedException();
    }
}
