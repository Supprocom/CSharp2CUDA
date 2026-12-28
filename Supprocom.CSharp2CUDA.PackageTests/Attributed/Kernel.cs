using System;
using Supprocom.CSharp2CUDA;
using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

[TranspileToCUDA(@"cuda\Attributed.cu")]
public static unsafe class AttributedKernel
{
    [CudaGlobal]
    public static void Apply(int* values)
    {
        int index = (int)threadIdx.x;
        values[index] += 1;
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
    }
}
