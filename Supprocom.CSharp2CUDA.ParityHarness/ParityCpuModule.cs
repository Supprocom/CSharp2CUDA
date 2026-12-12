using System.Collections.Immutable;
using System.Reflection;
using System.Runtime.Loader;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>
/// The case sources compiled by Roslyn into an in-memory assembly, loaded into a collectible load context.
/// The methods run as ordinary managed code, which is the reference the device is compared with.
/// </summary>
internal sealed class ParityCpuModule : IDisposable
{
    private static readonly Lazy<ImmutableArray<MetadataReference>> References = new(CreateReferences);

    private readonly AssemblyLoadContext context;
    private readonly Assembly assembly;
    private bool disposed;

    private ParityCpuModule(AssemblyLoadContext loadContext, Assembly loaded)
    {
        context = loadContext;
        assembly = loaded;
    }

    /// <summary>Compiles the sources. Returns null and the error text when the C# does not compile.</summary>
    public static ParityCpuModule? Compile(IEnumerable<CudaSourceText> sources, out string? error)
    {
        var parse = new CSharpParseOptions(LanguageVersion.CSharp14);
        var trees = sources.Select(source => CSharpSyntaxTree.ParseText(
            SourceText.From(source.Text, Encoding.UTF8, SourceHashAlgorithm.Sha256),
            parse,
            source.Path));
        var compilation = CSharpCompilation.Create(
            "ParityCpu" + Guid.NewGuid().ToString("N"),
            trees,
            References.Value,
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release,
                checkOverflow: false,
                allowUnsafe: true,
                nullableContextOptions: NullableContextOptions.Enable));
        using var stream = new MemoryStream();
        var emitted = compilation.Emit(stream);
        if (!emitted.Success)
        {
            error = string.Join(
                Environment.NewLine,
                emitted.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error));
            return null;
        }
        stream.Position = 0;
        var loadContext = new AssemblyLoadContext("parity-cpu", isCollectible: true);
        var loaded = loadContext.LoadFromStream(stream);
        error = null;
        return new ParityCpuModule(loadContext, loaded);
    }

    internal Type GetType(string name) => assembly.GetType(name, throwOnError: true)!;

    public ParityCpuRun Evaluate(ParityCase parityCase, ParityInputs inputs)
    {
        ArgumentNullException.ThrowIfNull(parityCase);
        ArgumentNullException.ThrowIfNull(inputs);
        var type = assembly.GetType(parityCase.ClassName, throwOnError: true)!;
        var method = type.GetMethod(parityCase.MethodName, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new MissingMethodException(parityCase.ClassName, parityCase.MethodName);
        var count = inputs.Count;
        var results = new ulong[count];
        var threw = new bool[count];
        var threwCount = 0;
        string? threwType = null;
        var arguments = new object[parityCase.Parameters.Length];
        var called = Array.ConvertAll(arguments, _ => new ulong[count]);
        for (var index = 0; index < count; index++)
        {
            for (var parameter = 0; parameter < arguments.Length; parameter++)
            {
                arguments[parameter] = ParityTypes.FromBits(parityCase.Parameters[parameter], inputs.Bits(parameter, index));
                called[parameter][index] = ParityTypes.ToBits(parityCase.Parameters[parameter], arguments[parameter]);
            }
            try
            {
                var value = method.Invoke(null, arguments)!;
                results[index] = ParityTypes.ToBits(parityCase.Return, value);
            }
            catch (TargetInvocationException exception)
            {
                threw[index] = true;
                threwCount++;
                threwType ??= (exception.InnerException ?? exception).GetType().Name;
            }
        }
        return new ParityCpuRun { Results = results, Threw = threw, ThrewCount = threwCount, ThrewType = threwType, Called = called };
    }

    /// <summary>The input digest computed on the CPU side: the arguments the CPU was actually called with, packed.</summary>
    public static string DigestOfCalls(ParityCase parityCase, ParityCpuRun run)
    {
        ArgumentNullException.ThrowIfNull(parityCase);
        ArgumentNullException.ThrowIfNull(run);
        var safe = run.SafeIndices();
        var columns = new ulong[parityCase.Parameters.Length][];
        for (var parameter = 0; parameter < columns.Length; parameter++)
        {
            var column = new ulong[safe.Count];
            for (var position = 0; position < safe.Count; position++)
                column[position] = run.Called[parameter][safe[position]];
            columns[parameter] = column;
        }
        return ParityInputs.Digest(parityCase.Parameters, columns);
    }

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        context.Unload();
    }

    private static ImmutableArray<MetadataReference> CreateReferences()
    {
        var references = new Dictionary<string, MetadataReference>(StringComparer.Ordinal);
        if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trusted)
        {
            foreach (var path in trusted.Split(Path.PathSeparator))
                references[path] = MetadataReference.CreateFromFile(path);
        }
        var core = typeof(TranspileToCUDAAttribute).Assembly.Location;
        references[core] = MetadataReference.CreateFromFile(core);
        return [.. references.Values];
    }
}
