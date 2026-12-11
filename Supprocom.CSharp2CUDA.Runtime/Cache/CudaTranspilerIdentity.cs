using System.Reflection;

namespace Supprocom.CSharp2CUDA.Runtime;

internal sealed record CudaTranspilerIdentity(Guid ModuleVersionId, string InformationalVersion)
{
    internal static CudaTranspilerIdentity Current { get; } = FromAssembly(typeof(CudaTranspiler).Assembly);

    internal static CudaTranspilerIdentity FromAssembly(Assembly assembly) =>
        new(
            assembly.ManifestModule.ModuleVersionId,
            assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? string.Empty);
}
