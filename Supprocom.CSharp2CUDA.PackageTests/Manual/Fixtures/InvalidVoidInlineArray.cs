using System.Runtime.CompilerServices;
using Supprocom.CSharp2CUDA;

internal static unsafe class InvalidVoidInlineArrayModule
{
    [InlineArray(3)]
    public struct InvalidStorage
    {
        public decimal values;
    }

    [CudaGlobal]
    private static void Run()
    {
    }
}
