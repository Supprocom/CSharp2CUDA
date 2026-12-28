using System.Threading;
using Supprocom.CSharp2CUDA;

[TranspileToCUDA(@"cuda\MaintenanceContracts.cu")]
public static unsafe class MaintenanceContractKernel
{
    public struct Payload
    {
        public fixed int values[3];
    }

    [CudaGlobal(Name = "maintenance_contracts")]
    public static void Run(byte* mapped, Payload* payload, ulong* output)
    {
        int ready = Volatile.Read(ref *(int*)mapped);
        payload->values[0] = ready;
        Volatile.Write(ref *(int*)(mapped + 4UL), ready + 1);
        output[0] = Cuda.GlobalTimer();
    }
}
