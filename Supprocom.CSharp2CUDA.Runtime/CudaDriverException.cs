using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaDriverException : Exception
{
    public CudaDriverException()
    {
        ErrorName = string.Empty;
        Operation = string.Empty;
        Log = string.Empty;
    }

    public CudaDriverException(string message)
        : base(message)
    {
        ErrorName = string.Empty;
        Operation = string.Empty;
        Log = string.Empty;
    }

    public CudaDriverException(string message, Exception innerException)
        : base(message, innerException)
    {
        ErrorName = string.Empty;
        Operation = string.Empty;
        Log = string.Empty;
    }

    public CudaDriverException(int code, string errorName, string operation, string log)
        : base(FormatMessage(code, errorName, operation, log))
    {
        Code = code;
        ErrorName = errorName;
        Operation = operation;
        Log = log;
    }

    internal CudaDriverException(
        int code,
        string errorName,
        string operation,
        string log,
        Exception? innerException)
        : base(FormatMessage(code, errorName, operation, log), innerException)
    {
        Code = code;
        ErrorName = errorName;
        Operation = operation;
        Log = log;
    }

    public int Code { get; }
    public string ErrorName { get; }
    public string Operation { get; }
    public string Log { get; }

    internal static void Require(int result, string operation, string log = "")
    {
        if (result != 0)
            throw Create(result, operation, log);
    }

    internal static CudaDriverException Create(
        int result,
        string operation,
        string log,
        Exception? innerException = null)
    {
        var name = DriverNative.GetErrorName(result, out var pointer) == 0
            ? Marshal.PtrToStringUTF8(pointer) ?? "unknown"
            : "unknown";
        return new CudaDriverException(result, name, operation, log, innerException);
    }

    private static string FormatMessage(int code, string errorName, string operation, string log) =>
        log.Length == 0
            ? $"{operation} failed with CUDA driver result {code} ({errorName})."
            : $"{operation} failed with CUDA driver result {code} ({errorName}).{Environment.NewLine}{log}";
}
