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

    /// <summary>
    /// Returns the compilation with a new event queue and model cache, and the function that empties that queue after
    /// the compiler has read.
    /// </summary>
    public static CSharpCompilation Attach(CSharpCompilation compilation, out Func<int> keepBoundBodies) =>
        Members.Value.Attach(compilation, out keepBoundBodies);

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
        private const string TryDequeueName = "TryDequeue";
        private const string ModelWithBoundBodyName = "SemanticModelWithCachedBoundNodes";
        private const string WithSemanticModelProviderName = "WithSemanticModelProvider";
        private const string WithEventQueueName = "WithEventQueue";

        /// <summary>Every name looked up, as the error and the tests report them.</summary>
        public static readonly IReadOnlyList<string> Names =
        [
            Queue,
            $"{Queue}.{TryDequeueName}",
            Event,
            ModelProvider,
            SymbolDeclared,
            $"{SymbolDeclared}.{ModelWithBoundBodyName}",
            $"{Compilation}.{WithSemanticModelProviderName}",
            $"{Compilation}.{WithEventQueueName}",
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
            var modelWithBoundBody = symbolDeclared.GetProperty(ModelWithBoundBodyName, AnyInstance);

            return new CompilerMembers(
                queue.GetConstructor(AnyInstance, Type.EmptyTypes) ?? throw Missing(compiler, Queue),
                modelProvider.GetConstructor(AnyInstance, Type.EmptyTypes) ?? throw Missing(compiler, ModelProvider),
                FindMethod(compiler, compilation, Compilation, WithSemanticModelProviderName, modelProvider, compilation),
                FindMethod(compiler, compilation, Compilation, WithEventQueueName, queue, compilation),
                FindMethod(compiler, queue, Queue, TryDequeueName, compilationEvent.MakeByRefType(), typeof(bool)),
                symbolDeclared,
                modelWithBoundBody is not null && semanticModel.IsAssignableFrom(modelWithBoundBody.PropertyType)
                    ? modelWithBoundBody
                    : throw Missing(compiler, $"{SymbolDeclared}.{ModelWithBoundBodyName}"));
        }

        /// <summary>
        /// Returns the compilation with a new event queue and model cache, and the function that empties that queue.
        /// Reading an event's model is what stores its bound body in the compilation's semantic model; the function
        /// returns how many bodies were stored.
        /// </summary>
        public CSharpCompilation Attach(CSharpCompilation compilation, out Func<int> keepBoundBodies)
        {
            var events = NewQueue.Invoke(null);
            keepBoundBodies = () => KeepBoundBodies(events);
            var withModelCache = WithSemanticModelProvider.Invoke(compilation, [NewModelProvider.Invoke(null)]);
            return WithEventQueue.Invoke(withModelCache, [events]) as CSharpCompilation
                ?? throw Missing(WithEventQueue.Module.Assembly, $"{Compilation}.{WithEventQueueName}");
        }

        private int KeepBoundBodies(object events)
        {
            var kept = 0;
            object?[] next = [null];
            while (TryDequeue.Invoke(events, next) is true)
            {
                if (SymbolDeclaredEvent.IsInstanceOfType(next[0]) && ModelWithBoundBody.GetValue(next[0]) is not null)
                    kept++;
            }

            return kept;
        }

        private static Type FindType(Assembly compiler, string name) =>
            compiler.GetType(name, throwOnError: false) ?? throw Missing(compiler, name);

        // The method of that name which takes the one argument and returns the type.
        private static MethodInfo FindMethod(Assembly compiler, Type type, string typeName, string name, Type argument, Type returns) =>
            type.GetMethod(name, AnyInstance, [argument]) is { } method && returns.IsAssignableFrom(method.ReturnType)
                ? method
                : throw Missing(compiler, $"{typeName}.{name}");

        private static NotSupportedException Missing(Assembly compiler, string name)
        {
            var version = compiler.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion
                ?? compiler.GetName().Version?.ToString();
            return new NotSupportedException(
                $"CSharp2CUDA can't read C# with this C# compiler: Microsoft.CodeAnalysis {version} has no '{name}' of the shape it uses.");
        }
    }
}
