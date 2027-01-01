using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.Compilation;

/// <summary>
/// Chooses, before the compiler reads a module, the assemblies of a reference set that its text can reach. Reading
/// against the chosen ones gives what reading against all of them gives.
/// </summary>
internal sealed class ReferenceChoice
{
    private const string OperatorPrefix = "op_";
    private const string DynamicKeyword = "dynamic";

    // The names the compiler looks up for a construct without the text writing them.
    private static readonly string[] NamesTheCompilerWrites =
    [
        "GetEnumerator", "GetAsyncEnumerator", "MoveNext", "MoveNextAsync", "Current", "GetAwaiter", "Deconstruct", "Add",
        "Dispose", "DisposeAsync", "GetPinnableReference", "Length", "Count", "Slice",
        "Select", "SelectMany", "Where", "Join", "GroupJoin", "OrderBy", "OrderByDescending", "ThenBy",
        "ThenByDescending", "GroupBy", "Cast",
    ];

    // The types the compiler needs for a value of type dynamic, which it finds by their full names. Of the types it
    // looks up by itself, these are the ones C# text can need from outside the core library without naming one.
    private static readonly (string Namespace, string Name)[] TypesOfDynamic =
    [
        ("System.Runtime.CompilerServices", "DynamicAttribute"),
        ("System.Runtime.CompilerServices", "CallSite"),
        ("System.Runtime.CompilerServices", "CallSiteBinder"),
        ("Microsoft.CSharp.RuntimeBinder", "Binder"),
        ("Microsoft.CSharp.RuntimeBinder", "CSharpArgumentInfo"),
        ("Microsoft.CSharp.RuntimeBinder", "CSharpArgumentInfoFlags"),
        ("Microsoft.CSharp.RuntimeBinder", "CSharpBinderFlags"),
    ];

    private readonly ImmutableArray<ReferenceNames> assemblies;
    private readonly Dictionary<string, int> indexByAssemblyName = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, List<(int Assembly, string Namespace)>> reachableByName =
        new(StringComparer.Ordinal);
    private readonly Dictionary<string, List<(string Namespace, List<int> Assemblies)>> namespacesByLastName =
        new(StringComparer.Ordinal);
    private readonly List<int> operatorAssemblies = [];
    private readonly int? coreLibrary;

    public ReferenceChoice(ImmutableArray<ReferenceNames> assemblies)
    {
        this.assemblies = assemblies;
        var namespaceAssemblies = new Dictionary<string, List<int>>(StringComparer.Ordinal);
        for (var index = 0; index < assemblies.Length; index++)
        {
            var assembly = assemblies[index];
            _ = indexByAssemblyName.TryAdd(assembly.AssemblyName, index);
            foreach (var (name, typeNamespace) in assembly.ReachableNames)
            {
                if (name.StartsWith(OperatorPrefix, StringComparison.Ordinal) && !operatorAssemblies.Contains(index))
                    operatorAssemblies.Add(index);
                if (!reachableByName.TryGetValue(name, out var declarations))
                    reachableByName.Add(name, declarations = []);
                declarations.Add((index, typeNamespace));
                // The core library is the compiler's: the assembly that declares System.Object and refers to no other.
                if (coreLibrary is null &&
                    assembly.ReferencedAssemblies.IsEmpty &&
                    string.Equals(typeNamespace, nameof(System), StringComparison.Ordinal) &&
                    string.Equals(name, nameof(Object), StringComparison.Ordinal))
                    coreLibrary = index;
            }

            foreach (var declared in assembly.Namespaces)
            {
                if (!namespaceAssemblies.TryGetValue(declared, out var declaring))
                {
                    namespaceAssemblies.Add(declared, declaring = []);
                    var lastName = LastName(declared);
                    if (!namespacesByLastName.TryGetValue(lastName, out var sameLastName))
                        namespacesByLastName.Add(lastName, sameLastName = []);
                    sameLastName.Add((declared, declaring));
                }

                declaring.Add(index);
            }
        }
    }

    /// <summary>The position of the assembly with this simple name, if the reference set has one.</summary>
    public bool TryGetAssembly(string assemblyName, out int index) =>
        indexByAssemblyName.TryGetValue(assemblyName, out index);

    /// <summary>The assemblies to read the text against, as positions in the reference set, in its order.</summary>
    public bool[] Choose(HashSet<string> identifiers, IEnumerable<int> always)
    {
        var chosen = new bool[assemblies.Length];
        var pending = new Stack<int>();
        if (coreLibrary is { } core)
            Take(chosen, pending, core);
        foreach (var index in always)
            Take(chosen, pending, index);
        foreach (var index in operatorAssemblies)
            Take(chosen, pending, index);
        foreach (var name in identifiers)
            TakeReachable(name, identifiers, chosen, pending);
        foreach (var name in NamesTheCompilerWrites)
            TakeReachable(name, identifiers, chosen, pending);
        if (identifiers.Contains(DynamicKeyword))
            TakeTypesOfDynamic(chosen, pending);
        TakeNamedNamespaces(identifiers, chosen, pending);

        // A chosen assembly brings every assembly it refers to.
        while (pending.TryPop(out var index))
        {
            foreach (var referenced in assemblies[index].ReferencedAssemblies)
            {
                if (indexByAssemblyName.TryGetValue(referenced, out var referencedIndex))
                    Take(chosen, pending, referencedIndex);
            }
        }

        return chosen;
    }

    private static void Take(bool[] chosen, Stack<int> pending, int index)
    {
        if (!chosen[index])
        {
            chosen[index] = true;
            pending.Push(index);
        }
    }

    private void TakeReachable(string name, HashSet<string> identifiers, bool[] chosen, Stack<int> pending)
    {
        if (!reachableByName.TryGetValue(name, out var declarations))
            return;
        foreach (var (assembly, declaredIn) in declarations)
        {
            if (CanReachNamespace(declaredIn, identifiers))
                Take(chosen, pending, assembly);
        }
    }

    private void TakeTypesOfDynamic(bool[] chosen, Stack<int> pending)
    {
        foreach (var (declaredIn, name) in TypesOfDynamic)
        {
            if (!reachableByName.TryGetValue(name, out var declarations))
                continue;
            foreach (var (assembly, typeNamespace) in declarations)
            {
                if (string.Equals(typeNamespace, declaredIn, StringComparison.Ordinal))
                    Take(chosen, pending, assembly);
            }
        }
    }

    // A namespace that the text names has to exist, even if the text reaches nothing in it: one assembly that declares
    // it is taken when none is chosen yet.
    private void TakeNamedNamespaces(HashSet<string> identifiers, bool[] chosen, Stack<int> pending)
    {
        foreach (var name in identifiers)
        {
            if (!namespacesByLastName.TryGetValue(name, out var named))
                continue;
            foreach (var (declared, declaring) in named)
            {
                if (CanReachNamespace(declared, identifiers) && !declaring.Exists(index => chosen[index]))
                    Take(chosen, pending, declaring[0]);
            }
        }
    }

    // Text reaches a namespace only by writing each of its names: in a using, a qualified name or its own namespace.
    private static bool CanReachNamespace(string dottedName, HashSet<string> identifiers)
    {
        var remaining = dottedName.AsSpan();
        var lookup = identifiers.GetAlternateLookup<ReadOnlySpan<char>>();
        while (remaining.Length > 0)
        {
            var dot = remaining.IndexOf('.');
            var name = dot < 0 ? remaining : remaining[..dot];
            if (!lookup.Contains(name))
                return false;
            remaining = dot < 0 ? default : remaining[(dot + 1)..];
        }

        return true;
    }

    private static string LastName(string dottedName)
    {
        var dot = dottedName.LastIndexOf('.');
        return dot < 0 ? dottedName : dottedName[(dot + 1)..];
    }
}
