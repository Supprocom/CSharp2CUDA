namespace Supprocom.CSharp2CUDA.Runtime;

internal interface ICudaCompilerBackend
{
    CudaCompilerIdentity Identity { get; }

    CudaCompiledImage Compile(CudaCompileRequest request);
}
