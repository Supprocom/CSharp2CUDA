using System.Reflection;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Supprocom.CSharp2CUDA.Compilation;

/// <summary>
/// Makes the C# compiler keep every method body it binds, so the operations the translator reads come from the same binding
/// as the compiler's diagnostics and nothing is bound twice.
/// </summary>
/// <remarks>
/// The compiler does this for its own analyzers: a compilation with an event queue and a caching semantic model provider
/// queues one event for each symbol it compiles, and each event hands the bound body to the compilation's semantic model.
/// The members used for it are not public. They are looked up once, in the compiler that is loaded, and a member that is
/// missing or has another shape is an error that names it.
/// </remarks>
internal static class CompilerEventQueue
{
    private static readonly Lazy<CompilerMembers> Members = new(
        static () => CompilerMembers.Find(typeof(Microsoft.CodeAnalysis.Compilation).Assembly),
        LazyThreadSafetyMode.ExecutionAndPublication);

    /// <summary>Returns the compilation with a new event queue and model cache, and the queue.</summary>
    public static CSharpCompilation Attach(CSharpCompilation compilation, out object events)
    {
        var members = Members.Value;
        events = members.NewQueue.Invoke(null);
        var withModelCache = members.WithSemanticModelProvider.Invoke(compilation, [members.NewModelProvider.Invoke(null)]);
        return (CSharpCompilation)members.WithEventQueue.Invoke(withModelCache, [events])!;
    }

    /// <summary>
    /// Empties the queue. Reading an event's model is what stores its bound body in the compilation's semantic model.
    /// Returns how many bodies were stored.
    /// </summary>
    public static int KeepBoundBodies(object events)
    {
        var members = Members.Value;
        var kept = 0;
        var next = new object?[1];
        while ((bool)members.TryDequeue.Invoke(events, next)!)
        {
            if (members.SymbolDeclaredEvent.IsInstanceOfType(next[0]) &&
                members.ModelWithBoundBody.GetValue(next[0]) is not null)
            {
                kept++;
            }
        }

        return kept;
    }

    /// <summary>The compiler's members behind <see cref="CompilerEventQueue"/>, found by name in one compiler assembly.</summary>
    internal sealed record CompilerMembers(
        ConstructorInfo NewQueue,
        ConstructorInfo NewModelProvider,
        MethodInfo WithSemanticModelProvider,
        MethodInfo WithEventQueue,
        MethodInfo TryDequeue,
        Type SymbolDeclaredEvent,
        PropertyInfo ModelWithBoundBody)
    {
        private const BindingFlags AnyInstance = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        private const string Diagnostics = "Microsoft.CodeAnalysis.Diagnostics.";
        private const string Queue = Diagnostics + "AsyncQueue`1";
        private const string Event = Diagnostics + "CompilationEvent";
        private const string ModelProvider = Diagnostics + "CachingSemanticModelProvider";
        private const string SymbolDeclared = Diagnostics + "SymbolDeclaredCompilationEvent";
        private const string Compilation = "Microsoft.CodeAnalysis.Compilation";

        /// <summary>Every name looked up, as the error and the tests report them.</summary>
        public static readonly IReadOnlyList<string> Names =
        [
            Queue,
            Queue + ".TryDequeue",
            Event,
            ModelProvider,
            SymbolDeclared,
            SymbolDeclared + ".SemanticModelWithCachedBoundNodes",
            Compilation + ".WithSemanticModelProvider",
            Compilation + ".WithEventQueue",
        ];

        /// <param name="compiler">The assembly Microsoft.CodeAnalysis of the compiler to look in.</param>
        /// <exception cref="NotSupportedException">A member is missing or has another shape.</exception>
        public static CompilerMembers Find(Assembly compiler)
        {
            var compilation = FindType(compiler, Compilation);
            var semanticModel = FindType(compiler, "Microsoft.CodeAnalysis.SemanticModel");
            var compilationEvent = FindType(compiler, Event);
            var queue = FindType(compiler, Queue).MakeGenericType(compilationEvent);
            var modelProvider = FindType(compiler, ModelProvider);
            var symbolDeclared = FindType(compiler, SymbolDeclared);
            var modelWithBoundBody = symbolDeclared.GetProperty("SemanticModelWithCachedBoundNodes", AnyInstance);

            return new CompilerMembers(
                queue.GetConstructor(AnyInstance, Type.EmptyTypes) ?? throw Missing(compiler, Queue),
                modelProvider.GetConstructor(AnyInstance, Type.EmptyTypes) ?? throw Missing(compiler, ModelProvider),
                FindMethod(compiler, compilation, "WithSemanticModelProvider", modelProvider, compilation),
                FindMethod(compiler, compilation, "WithEventQueue", queue, compilation),
                FindMethod(compiler, queue, "TryDequeue", compilationEvent, typeof(bool)),
                symbolDeclared,
                modelWithBoundBody is not null && semanticModel.IsAssignableFrom(modelWithBoundBody.PropertyType)
                    ? modelWithBoundBody
                    : throw Missing(compiler, SymbolDeclared + ".SemanticModelWithCachedBoundNodes"));
        }

        private static Type FindType(Assembly compiler, string name) =>
            compiler.GetType(name, throwOnError: false) ?? throw Missing(compiler, name);

        // The method of that name with one parameter that takes the argument, by value or as an out parameter.
        private static MethodInfo FindMethod(Assembly compiler, Type type, string name, Type argument, Type returns)
        {
            foreach (var method in type.GetMethods(AnyInstance))
            {
                if (string.Equals(method.Name, name, StringComparison.Ordinal) &&
                    returns.IsAssignableFrom(method.ReturnType) &&
                    method.GetParameters() is [var parameter] &&
                    (parameter.ParameterType.IsByRef ? parameter.ParameterType.GetElementType()! : parameter.ParameterType)
                        .IsAssignableFrom(argument))
                {
                    return method;
                }
            }

            throw Missing(compiler, $"{type.FullName!.Split('[')[0]}.{name}");
        }

        private static NotSupportedException Missing(Assembly compiler, string name)
        {
            var version = compiler.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion
                ?? compiler.GetName().Version?.ToString();
            return new NotSupportedException(
                $"CSharp2CUDA can't read C# with this C# compiler: Microsoft.CodeAnalysis {version} has no '{name}' of the shape it uses.");
        }
    }
}
