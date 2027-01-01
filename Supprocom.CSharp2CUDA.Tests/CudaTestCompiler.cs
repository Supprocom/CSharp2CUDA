using System.Collections.Immutable;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Xunit;

#pragma warning disable IDE0161 // This file declares both the test compiler helper and the Functions stub for compiled fixtures.
namespace Supprocom.CSharp2CUDA.Tests
{
    internal static class CudaTestCompiler
    {
        private const string FunctionsNamespaceMarker = "namespace Supprocom.CSharp2CUDA.Functions";

        private const string FunctionsStubSource = """
            using System;
            using System.Runtime.CompilerServices;

            namespace Supprocom.CSharp2CUDA.Functions;

            [AttributeUsage(AttributeTargets.All)]
            internal sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [CudaName("uint3")]
            public struct uint3
            {
                public uint x;
                public uint y;
                public uint z;
            }

            [CudaName("dim3")]
            public struct dim3
            {
                public uint x;
                public uint y;
                public uint z;

                public dim3(uint x, uint y = 1, uint z = 1)
                {
                    this.x = x;
                    this.y = y;
                    this.z = z;
                }
            }

            public static unsafe class CudaCalls
            {
                [CudaName("threadIdx")] public static uint3 threadIdx => default;
                [CudaName("blockIdx")] public static uint3 blockIdx => default;
                [CudaName("blockDim")] public static uint3 blockDim => default;
                [CudaName("gridDim")] public static uint3 gridDim => default;
                [CudaName("__syncthreads")] public static void __syncthreads() { }
                [CudaName("__syncwarp")] public static void __syncwarp(uint mask = 0xffffffffu) { }
                [CudaName("__threadfence")] public static void __threadfence() { }
                [CudaName("__threadfence_system")] public static void __threadfence_system() { }
                [CudaName("__nanosleep")] public static void __nanosleep(uint ns) { }
                [CudaName("__shfl_down_sync")] public static int __shfl_down_sync(uint mask, int var, uint delta, int width = 32) => var;
                [CudaName("__shared__")] public static ref T shared<T>(string name, [CallerFilePath] string file = "", [CallerMemberName] string member = "") where T : unmanaged => throw new InvalidOperationException();
                [CudaName("__shared__")] public static Span<T> sharedArray<T>(string name, int length, [CallerFilePath] string file = "", [CallerMemberName] string member = "") where T : unmanaged => default;
                [CudaName("extern __shared__")] public static Span<T> sharedDynamic<T>() where T : unmanaged => default;
                [CudaName("signbit")] public static int signbit(double x) => 0;
                [CudaName("signbit")] public static int signbit(float x) => 0;
                [CudaName("log")] public static double log(double x) => x;
                [CudaName("log1p")] public static double log1p(double x) => x;
                [CudaName("exp")] public static double exp(double x) => x;
                [CudaName("pow")] public static double pow(double x, double y) => x;
                [CudaName("atomicAdd")] public static int atomicAdd(ref int address, int val) => address;
                [CudaName("atomicAdd")] public static uint atomicAdd(ref uint address, uint val) => address;
                [CudaName("atomicAdd")] public static ulong atomicAdd(ref ulong address, ulong val) => address;
                [CudaName("atomicAdd")] public static float atomicAdd(ref float address, float val) => address;
                [CudaName("atomicAdd")] public static double atomicAdd(ref double address, double val) => address;
                [CudaName("atomicExch")] public static int atomicExch(ref int address, int val) => address;
                [CudaName("atomicExch")] public static uint atomicExch(ref uint address, uint val) => address;
                [CudaName("atomicExch")] public static ulong atomicExch(ref ulong address, ulong val) => address;
                [CudaName("atomicExch")] public static float atomicExch(ref float address, float val) => address;
                [CudaName("atomicCAS")] public static int atomicCAS(ref int address, int compare, int val) => address;
                [CudaName("atomicCAS")] public static uint atomicCAS(ref uint address, uint compare, uint val) => address;
                [CudaName("atomicCAS")] public static ulong atomicCAS(ref ulong address, ulong compare, ulong val) => address;
                [CudaName("atomicCAS")] public static ushort atomicCAS(ref ushort address, ushort compare, ushort val) => address;
                [CudaName("atomicMin")] public static int atomicMin(ref int address, int val) => address;
                [CudaName("atomicMin")] public static uint atomicMin(ref uint address, uint val) => address;
                [CudaName("atomicMin")] public static ulong atomicMin(ref ulong address, ulong val) => address;
                [CudaName("atomicMin")] public static long atomicMin(ref long address, long val) => address;
                [CudaName("atomicXor")] public static int atomicXor(ref int address, int val) => address;
                [CudaName("atomicXor")] public static uint atomicXor(ref uint address, uint val) => address;
                [CudaName("atomicXor")] public static ulong atomicXor(ref ulong address, ulong val) => address;
            }
            """;

        private static readonly Lazy<ImmutableArray<MetadataReference>> References =
            new(CreateReferences, LazyThreadSafetyMode.ExecutionAndPublication);

        private static readonly Lazy<string> LazyFunctionsStubAssemblyPath =
            new(CreateFunctionsStubAssemblyPath, LazyThreadSafetyMode.ExecutionAndPublication);

        private static readonly Lazy<MetadataReference> LazyFunctionsStubReference =
            new(() => MetadataReference.CreateFromFile(LazyFunctionsStubAssemblyPath.Value), LazyThreadSafetyMode.ExecutionAndPublication);

        private static readonly Lazy<ImmutableArray<MetadataReference>> ReferencesWithFunctions =
            new(CreateReferencesWithFunctions, LazyThreadSafetyMode.ExecutionAndPublication);

        public static string FunctionsStubAssemblyPath => LazyFunctionsStubAssemblyPath.Value;

        public static MetadataReference FunctionsStubReference => LazyFunctionsStubReference.Value;

        // A refusal proves nothing about the translator when the body does not compile as C#. xunit cuts off a printed
        // collection, so the message carries every diagnostic, the errors first.
        public static void AssertRefused(CudaTranspilationResult result, string? id = null)
        {
            ArgumentNullException.ThrowIfNull(result);
            var all = string.Join(
                Environment.NewLine,
                result.Diagnostics.OrderByDescending(static item => item.Severity).Select(static item => item.ToString()));
            Assert.False(result.Succeeded, all + Environment.NewLine + result.Source);
            var compiles = !result.Diagnostics.Any(static item =>
                item.Severity == DiagnosticSeverity.Error && !item.Id.StartsWith("CS2CUDA", StringComparison.Ordinal));
            Assert.True(compiles, all);
            var reported = id is null || result.Diagnostics.Any(item => string.Equals(item.Id, id, StringComparison.Ordinal));
            Assert.True(reported, all);
        }

        // The CUDA of an accepted translation. A refused one fails with every diagnostic.
        public static string Translated(CudaTranspilationResult result)
        {
            ArgumentNullException.ThrowIfNull(result);
            Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
            return result.Source;
        }

        public static string Translate(string source, CudaTranspilationOptions? options = null) =>
            Translated(Transpile(source, options));

        // For a test that needs one marked class and doesn't care about its name.
        public static string Module(string members, string types = "", string usings = "") =>
            Class("[TranspileToCUDA]\ninternal static unsafe class Module", members, types, usings);

        public static string TranslateModule(string members, string types = "", string usings = "") =>
            Translate(Module(members, types, usings));

        // The same for marked methods: their class has no mark of its own.
        public static string Methods(string members, string types = "", string usings = "") =>
            Class("public static class Module", members, types, usings);

        public static string TranslateMethods(string members, string types = "", string usings = "") =>
            Translate(Methods(members, types, usings));

        private static string Class(string declaration, string members, string types, string usings) => $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            {{usings}}
            {{types}}
            {{declaration}}
            {
                {{members}}
            }
            """;

        public static void AssertContains(string source, params ReadOnlySpan<string> expected)
        {
            foreach (var text in expected)
                Assert.Contains(text, source, StringComparison.Ordinal);
        }

        public static CudaTranspilationResult Transpile(
            string source,
            CudaTranspilationOptions? options = null,
            string path = "input.cs")
        {
            ArgumentNullException.ThrowIfNull(source);
            ArgumentException.ThrowIfNullOrWhiteSpace(path);

            var compilation = CreateCompilation(source, path);

            return CudaTranspiler.Transpile(compilation, WithAttributeSelection(options));
        }

        public static CSharpCompilation CreateCompilation(
            string source,
            string path = "input.cs")
        {
            ArgumentNullException.ThrowIfNull(source);
            ArgumentException.ThrowIfNullOrWhiteSpace(path);

            var syntaxTree = CSharpSyntaxTree.ParseText(
                SourceText.From(source, Encoding.UTF8),
                new CSharpParseOptions(LanguageVersion.CSharp14),
                path);
            var references = source.Contains(FunctionsNamespaceMarker, StringComparison.Ordinal)
                ? References.Value
                : ReferencesWithFunctions.Value;
            return CSharpCompilation.Create(
                "Supprocom.CSharp2CUDA.Tests.Input",
                [syntaxTree],
                references,
                new CSharpCompilationOptions(
                    OutputKind.DynamicallyLinkedLibrary,
                    optimizationLevel: OptimizationLevel.Release,
                    checkOverflow: false,
                    allowUnsafe: true,
                    nullableContextOptions: NullableContextOptions.Enable));
        }

        public static CSharpCompilation AddSource(
            CSharpCompilation compilation,
            string source,
            string path)
        {
            ArgumentNullException.ThrowIfNull(compilation);
            ArgumentNullException.ThrowIfNull(source);
            ArgumentException.ThrowIfNullOrWhiteSpace(path);

            return compilation.AddSyntaxTrees(CSharpSyntaxTree.ParseText(
                SourceText.From(source, Encoding.UTF8),
                new CSharpParseOptions(LanguageVersion.CSharp14),
                path));
        }

        public static CudaTranspilationResult Transpile(
            CSharpCompilation compilation,
            CudaTranspilationOptions? options = null) =>
            CudaTranspiler.Transpile(compilation, WithAttributeSelection(options));

        private static CudaTranspilationOptions WithAttributeSelection(
            CudaTranspilationOptions? options) => new()
            {
                EmitLineDirectives = options?.EmitLineDirectives ?? true,
                SourceRoot = options?.SourceRoot,
                RequireExactMathOptions = options?.RequireExactMathOptions ?? true,
                Specializations = options?.Specializations ?? new Dictionary<string, object>(StringComparer.Ordinal),
                Cache = options?.Cache,
                TranspileAttributedClassesOnly = true
            };

        private static ImmutableArray<MetadataReference> CreateReferences()
        {
            var references = new Dictionary<string, MetadataReference>(
                StringComparer.OrdinalIgnoreCase);
            var testAssemblyPath = Path.GetFullPath(typeof(CudaTestCompiler).Assembly.Location);
            var testAssemblyFileName = Path.GetFileName(testAssemblyPath);
            if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
            {
                foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
                {
                    var fullPath = Path.GetFullPath(path);
                    if (!string.Equals(fullPath, testAssemblyPath, StringComparison.OrdinalIgnoreCase) &&
                        !string.Equals(Path.GetFileName(fullPath), testAssemblyFileName, StringComparison.OrdinalIgnoreCase))
                    {
                        references[fullPath] = MetadataReference.CreateFromFile(fullPath);
                    }
                }
            }

            var assemblyPath = Path.GetFullPath(typeof(Cuda).Assembly.Location);
            references[assemblyPath] = MetadataReference.CreateFromFile(assemblyPath);
            return references.Values.ToImmutableArray();
        }

        private static ImmutableArray<MetadataReference> CreateReferencesWithFunctions() =>
            References.Value.Add(LazyFunctionsStubReference.Value);

        private static string CreateFunctionsStubAssemblyPath()
        {
            var hash = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(FunctionsStubSource)));
            var stubPath = Path.Combine(
                Path.GetTempPath(),
                string.Concat("Supprocom.CSharp2CUDA.Functions.Stub.", hash[..16], ".dll"));
            if (File.Exists(stubPath))
                return stubPath;

            var syntaxTree = CSharpSyntaxTree.ParseText(
                SourceText.From(FunctionsStubSource, Encoding.UTF8),
                new CSharpParseOptions(LanguageVersion.CSharp14),
                "FunctionsStub.cs");
            var compilation = CSharpCompilation.Create(
                "Supprocom.CSharp2CUDA.Functions",
                [syntaxTree],
                References.Value,
                new CSharpCompilationOptions(
                    OutputKind.DynamicallyLinkedLibrary,
                    optimizationLevel: OptimizationLevel.Release,
                    checkOverflow: false,
                    allowUnsafe: true,
                    nullableContextOptions: NullableContextOptions.Enable));
            using var stream = new MemoryStream();
            var emit = compilation.Emit(stream);
            if (!emit.Success)
            {
                var errors = string.Join(
                    Environment.NewLine,
                    emit.Diagnostics.Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error));
                throw new InvalidOperationException("Failed to emit Functions stub reference: " + errors);
            }

            var tempPath = string.Concat(stubPath, ".", Guid.NewGuid().ToString("N"), ".tmp");
            File.WriteAllBytes(tempPath, stream.ToArray());
            try
            {
                File.Move(tempPath, stubPath, overwrite: false);
            }
            catch (IOException) when (File.Exists(stubPath))
            {
                try
                {
                    File.Delete(tempPath);
                }
                catch (IOException)
                {
                }
            }

            return stubPath;
        }
    }
}

#pragma warning disable CS8981, CA1004, CA1018, CA1019, CA1024, CA1026, CA1034, CA1045, CA1051, CA1062, CA1515, CA1707, CA1711, CA1716, CA1720, CA1801, CA1811, CA1812, CA1815, CA1822, IDE0051, IDE0060, IDE0130, IDE1006, MA0008, MA0048, RCS1163, RCS1213 // Test-only Functions stub mirroring Supprocom.CSharp2CUDA.Functions CUDA names for compiled fixtures.
namespace Supprocom.CSharp2CUDA.Functions
{
    [AttributeUsage(AttributeTargets.All)]
    internal sealed class CudaNameAttribute(string name) : Attribute
    {
        public string Name { get; } = name;
    }

    [CudaName("uint3")]
    [StructLayout(LayoutKind.Sequential)]
    public struct uint3
    {
        public uint x;
        public uint y;
        public uint z;

        public uint3(uint x, uint y = 0, uint z = 0)
        {
            this.x = x;
            this.y = y;
            this.z = z;
        }
    }

    [CudaName("dim3")]
    [StructLayout(LayoutKind.Sequential)]
    public struct dim3
    {
        public uint x;
        public uint y;
        public uint z;

        public dim3(uint x, uint y = 1, uint z = 1)
        {
            this.x = x;
            this.y = y;
            this.z = z;
        }
    }

    public static unsafe class CudaCalls
    {
        [CudaName("threadIdx")] public static uint3 threadIdx => default;
        [CudaName("blockIdx")] public static uint3 blockIdx => default;
        [CudaName("blockDim")] public static uint3 blockDim => default;
        [CudaName("gridDim")] public static uint3 gridDim => default;
        [CudaName("__syncthreads")] public static void __syncthreads() { }
        [CudaName("__syncwarp")] public static void __syncwarp(uint mask = 0xffffffffu) { }
        [CudaName("__threadfence")] public static void __threadfence() { }
        [CudaName("__threadfence_system")] public static void __threadfence_system() { }
        [CudaName("__nanosleep")] public static void __nanosleep(uint ns) { }
        [CudaName("__shfl_down_sync")] public static int __shfl_down_sync(uint mask, int var, uint delta, int width = 32) => var;
        [CudaName("__shared__")] public static ref T shared<T>(string name, [CallerFilePath] string file = "", [CallerMemberName] string member = "") where T : unmanaged => throw new InvalidOperationException();
        [CudaName("__shared__")] public static Span<T> sharedArray<T>(string name, int length, [CallerFilePath] string file = "", [CallerMemberName] string member = "") where T : unmanaged => default;
        [CudaName("extern __shared__")] public static Span<T> sharedDynamic<T>() where T : unmanaged => default;
        [CudaName("signbit")] public static int signbit(double x) => double.IsNegative(x) ? 1 : 0;
        [CudaName("signbit")] public static int signbit(float x) => float.IsNegative(x) ? 1 : 0;
        [CudaName("log")] public static double log(double x) => Math.Log(x);
        [CudaName("log1p")] public static double log1p(double x) => Math.Log(1.0 + x);
        [CudaName("exp")] public static double exp(double x) => Math.Exp(x);
        [CudaName("pow")] public static double pow(double x, double y) => Math.Pow(x, y);
        [CudaName("atomicAdd")] public static int atomicAdd(ref int address, int val) => address;
        [CudaName("atomicAdd")] public static uint atomicAdd(ref uint address, uint val) => address;
        [CudaName("atomicAdd")] public static ulong atomicAdd(ref ulong address, ulong val) => address;
        [CudaName("atomicAdd")] public static float atomicAdd(ref float address, float val) => address;
        [CudaName("atomicAdd")] public static double atomicAdd(ref double address, double val) => address;
        [CudaName("atomicExch")] public static int atomicExch(ref int address, int val) => address;
        [CudaName("atomicExch")] public static uint atomicExch(ref uint address, uint val) => address;
        [CudaName("atomicExch")] public static ulong atomicExch(ref ulong address, ulong val) => address;
        [CudaName("atomicExch")] public static float atomicExch(ref float address, float val) => address;
        [CudaName("atomicCAS")] public static int atomicCAS(ref int address, int compare, int val) => address;
        [CudaName("atomicCAS")] public static uint atomicCAS(ref uint address, uint compare, uint val) => address;
        [CudaName("atomicCAS")] public static ulong atomicCAS(ref ulong address, ulong compare, ulong val) => address;
        [CudaName("atomicCAS")] public static ushort atomicCAS(ref ushort address, ushort compare, ushort val) => address;
        [CudaName("atomicMin")] public static int atomicMin(ref int address, int val) => address;
        [CudaName("atomicMin")] public static uint atomicMin(ref uint address, uint val) => address;
        [CudaName("atomicMin")] public static ulong atomicMin(ref ulong address, ulong val) => address;
        [CudaName("atomicMin")] public static long atomicMin(ref long address, long val) => address;
        [CudaName("atomicXor")] public static int atomicXor(ref int address, int val) => address;
        [CudaName("atomicXor")] public static uint atomicXor(ref uint address, uint val) => address;
        [CudaName("atomicXor")] public static ulong atomicXor(ref ulong address, ulong val) => address;
    }
}
#pragma warning restore CS8981, CA1004, CA1018, CA1019, CA1024, CA1026, CA1034, CA1045, CA1051, CA1062, CA1515, CA1707, CA1711, CA1716, CA1720, CA1801, CA1811, CA1812, CA1815, CA1822, IDE0051, IDE0060, IDE0130, IDE1006, MA0008, MA0048, RCS1163, RCS1213
#pragma warning restore IDE0161
