using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaCompileException : Exception
{
    public CudaCompileException()
    {
        Log = string.Empty;
    }

    public CudaCompileException(string message)
        : base(message)
    {
        Log = string.Empty;
    }

    public CudaCompileException(string message, Exception innerException)
        : base(message, innerException)
    {
        Log = string.Empty;
    }

    public CudaCompileException(
        string operation,
        string log,
        ImmutableArray<string> options,
        int resultCode,
        string resultName)
        : base($"{operation} failed with NVRTC result {resultCode} ({resultName}).{Environment.NewLine}{log}")
    {
        Log = log;
        Options = options;
        ResultCode = resultCode;
    }

    public string Log { get; }
    public ImmutableArray<string> Options { get; }
    public int ResultCode { get; }
}
