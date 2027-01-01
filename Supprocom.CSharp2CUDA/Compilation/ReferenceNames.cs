using System.Collections.Immutable;
using System.Reflection.Metadata;

namespace Supprocom.CSharp2CUDA.Compilation;

/// <summary>
/// What C# text can reach in one assembly without a type of that assembly being given to it by another one: its
/// namespaces, its top-level types and the members of its extension classes, each by the name the text has to write.
/// </summary>
internal sealed class ReferenceNames
{
    private const string AttributeSuffix = "Attribute";
    private static readonly string[] AccessorPrefixes = ["get_", "set_"];

    private ReferenceNames(
        string assemblyName,
        ImmutableArray<string> referencedAssemblies,
        ImmutableArray<string> namespaces,
        ImmutableArray<(string Name, string Namespace)> reachableNames)
    {
        AssemblyName = assemblyName;
        ReferencedAssemblies = referencedAssemblies;
        Namespaces = namespaces;
        ReachableNames = reachableNames;
    }

    public string AssemblyName { get; }

    /// <summary>The simple names of the assemblies this one refers to, type forwards included.</summary>
    public ImmutableArray<string> ReferencedAssemblies { get; }

    /// <summary>Every namespace this assembly declares a type in, with the namespaces that contain it.</summary>
    public ImmutableArray<string> Namespaces { get; }

    /// <summary>
    /// The simple name of each top-level type (for a type named XAttribute also X) and of each member of an extension
    /// class, with the namespace it is declared in.
    /// </summary>
    public ImmutableArray<(string Name, string Namespace)> ReachableNames { get; }

    public static ReferenceNames Read(MetadataReader metadata)
    {
        var namespaces = new HashSet<string>(StringComparer.Ordinal);
        var names = new HashSet<(string Name, string Namespace)>();
        var extensionClasses = FindExtensionClasses(metadata);
        foreach (var handle in metadata.TypeDefinitions)
        {
            var type = metadata.GetTypeDefinition(handle);
            if (!type.GetDeclaringType().IsNil)
                continue;
            var typeNamespace = metadata.GetString(type.Namespace);
            var typeName = metadata.GetString(type.Name);
            var arity = typeName.IndexOf('`', StringComparison.Ordinal);
            if (arity >= 0)
                typeName = typeName[..arity];
            _ = names.Add((typeName, typeNamespace));
            if (typeName.EndsWith(AttributeSuffix, StringComparison.Ordinal) && typeName.Length > AttributeSuffix.Length)
                _ = names.Add((typeName[..^AttributeSuffix.Length], typeNamespace));
            AddWithContainingNamespaces(namespaces, typeNamespace);
            if (extensionClasses.Contains(handle))
                AddMemberNames(metadata, type, typeNamespace, names);
        }

        return new ReferenceNames(
            metadata.GetString(metadata.GetAssemblyDefinition().Name),
            ReadReferencedAssemblies(metadata),
            [.. namespaces],
            [.. names]);
    }

    /// <summary>The simple names of the assemblies that this metadata refers to.</summary>
    public static ImmutableArray<string> ReadReferencedAssemblies(MetadataReader metadata)
    {
        var references = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var handle in metadata.AssemblyReferences)
            _ = references.Add(metadata.GetString(metadata.GetAssemblyReference(handle).Name));
        return [.. references];
    }

    private static void AddWithContainingNamespaces(HashSet<string> namespaces, string typeNamespace)
    {
        var current = typeNamespace;
        while (current.Length > 0 && namespaces.Add(current))
        {
            var dot = current.LastIndexOf('.');
            current = dot < 0 ? string.Empty : current[..dot];
        }
    }

    // A member of an extension class can be called on a value of another assembly's type, so its name counts like a
    // type's. Accessors count under the property's name, and nested types hold the members of extension blocks.
    private static void AddMemberNames(
        MetadataReader metadata,
        TypeDefinition type,
        string typeNamespace,
        HashSet<(string Name, string Namespace)> names)
    {
        foreach (var methodHandle in type.GetMethods())
        {
            var name = metadata.GetString(metadata.GetMethodDefinition(methodHandle).Name);
            _ = names.Add((name, typeNamespace));
            foreach (var accessor in AccessorPrefixes)
            {
                if (name.StartsWith(accessor, StringComparison.Ordinal))
                    _ = names.Add((name[accessor.Length..], typeNamespace));
            }
        }

        foreach (var nestedHandle in type.GetNestedTypes())
            AddMemberNames(metadata, metadata.GetTypeDefinition(nestedHandle), typeNamespace, names);
    }

    // The types that carry System.Runtime.CompilerServices.ExtensionAttribute.
    private static HashSet<TypeDefinitionHandle> FindExtensionClasses(MetadataReader metadata)
    {
        var found = new HashSet<TypeDefinitionHandle>();
        foreach (var handle in metadata.CustomAttributes)
        {
            var attribute = metadata.GetCustomAttribute(handle);
            if (attribute.Parent.Kind == HandleKind.TypeDefinition && IsExtensionAttribute(metadata, attribute.Constructor))
                _ = found.Add((TypeDefinitionHandle)attribute.Parent);
        }

        return found;
    }

    private static bool IsExtensionAttribute(MetadataReader metadata, EntityHandle constructor)
    {
        StringHandle name;
        StringHandle typeNamespace;
        if (constructor.Kind == HandleKind.MemberReference)
        {
            var parent = metadata.GetMemberReference((MemberReferenceHandle)constructor).Parent;
            if (parent.Kind != HandleKind.TypeReference)
                return false;
            var type = metadata.GetTypeReference((TypeReferenceHandle)parent);
            name = type.Name;
            typeNamespace = type.Namespace;
        }
        else if (constructor.Kind == HandleKind.MethodDefinition)
        {
            var type = metadata.GetTypeDefinition(
                metadata.GetMethodDefinition((MethodDefinitionHandle)constructor).GetDeclaringType());
            name = type.Name;
            typeNamespace = type.Namespace;
        }
        else
        {
            return false;
        }

        return metadata.StringComparer.Equals(name, "ExtensionAttribute") &&
            metadata.StringComparer.Equals(typeNamespace, "System.Runtime.CompilerServices");
    }
}
