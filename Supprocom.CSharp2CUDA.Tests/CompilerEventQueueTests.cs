using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Compilation;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The translator reads C# through members of the C# compiler that are not public. They must be in the compiler the package
// pins, and in the compiler of every installed SDK, because in a build the translator runs inside the SDK's compiler.
public sealed class CompilerEventQueueTests
{
    [Fact]
    public void ThePinnedCompilerHasEveryMember()
    {
        var members = CompilerEventQueue.CompilerMembers.Find(typeof(Microsoft.CodeAnalysis.Compilation).Assembly);

        Assert.Equal("TryDequeue", members.TryDequeue.Name);
        Assert.Equal("WithEventQueue", members.WithEventQueue.Name);
        Assert.Equal("WithSemanticModelProvider", members.WithSemanticModelProvider.Name);
        Assert.Equal("SemanticModelWithCachedBoundNodes", members.ModelWithBoundBody.Name);
    }

    [Fact]
    public void TheCompilerOfEveryInstalledSdkHasEveryMember()
    {
        var sdkCompilers = FindSdkCompilers();
        Assert.True(sdkCompilers.Length > 0, "No SDK compiler found beside the runtime that runs this test.");

        foreach (var path in sdkCompilers)
        {
            var context = new AssemblyLoadContext(path, isCollectible: true);
            try
            {
                var compiler = context.LoadFromAssemblyPath(path);
                var found = Record.Exception(() => CompilerEventQueue.CompilerMembers.Find(compiler));
                Assert.True(found is null, $"{path}: {found?.Message}");
            }
            finally
            {
                context.Unload();
            }
        }
    }

    [Fact]
    public void AMissingMemberIsAnErrorThatNamesItAndTheCompiler()
    {
        var notACompiler = typeof(object).Assembly;

        var error = Assert.Throws<NotSupportedException>(() => CompilerEventQueue.CompilerMembers.Find(notACompiler));

        Assert.Contains("'Microsoft.CodeAnalysis.Compilation'", error.Message, StringComparison.Ordinal);
        Assert.Contains(
            notACompiler.GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion,
            error.Message,
            StringComparison.Ordinal);
    }

    [Fact]
    public void ACompilerThatHandsBackNoCSharpCompilationIsAnErrorThatNamesTheMember()
    {
        var found = CompilerEventQueue.CompilerMembers.Find(typeof(Microsoft.CodeAnalysis.Compilation).Assembly);
        var handsBackItsArgument = typeof(CompilerEventQueueTests).GetMethod(nameof(HandBack), BindingFlags.Static | BindingFlags.NonPublic)!;
        var changed = found with { WithEventQueue = handsBackItsArgument };

        var error = Assert.Throws<NotSupportedException>(() => changed.Attach(CudaTestCompiler.CreateCompilation("class C { }"), out _));

        Assert.Contains("'Microsoft.CodeAnalysis.Compilation.WithEventQueue'", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void EveryNameLookedUpIsListed()
    {
        var compiler = typeof(Microsoft.CodeAnalysis.Compilation).Assembly;

        foreach (var name in CompilerEventQueue.CompilerMembers.Names)
        {
            var typeName = compiler.GetType(name, throwOnError: false) is null ? name[..name.LastIndexOf('.')] : name;
            var type = compiler.GetType(typeName, throwOnError: false);
            Assert.True(type is not null, name);
            if (!string.Equals(typeName, name, StringComparison.Ordinal))
            {
                var member = name[(typeName.Length + 1)..];
                Assert.True(
                    type.GetMember(member, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic).Length > 0,
                    name);
            }
        }
    }

    private static object HandBack(object queue) => queue;

    // <dotnet>/shared/Microsoft.NETCore.App/<version>/ is where the runtime is; the SDKs are in <dotnet>/sdk/<version>/.
    private static string[] FindSdkCompilers()
    {
        var dotnetRoot = Path.GetFullPath(Path.Combine(RuntimeEnvironment.GetRuntimeDirectory(), "..", "..", ".."));
        var sdkRoot = Path.Combine(dotnetRoot, "sdk");
        return Directory.Exists(sdkRoot)
            ? [.. Directory.EnumerateDirectories(sdkRoot)
                .Select(static sdk => Path.Combine(sdk, "Roslyn", "bincore", "Microsoft.CodeAnalysis.dll"))
                .Where(File.Exists)
                .Order(StringComparer.Ordinal)]
            : [];
    }
}
