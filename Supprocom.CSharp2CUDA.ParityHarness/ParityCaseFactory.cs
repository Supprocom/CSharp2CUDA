using System.Collections.Immutable;
using System.Globalization;
using System.Text;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>Builds one-line parity cases: <c>public static R M(T a, U b) =&gt; expression;</c>.</summary>
public static class ParityCaseFactory
{
    public const string Namespace = "ParityCases";

    public const string MethodName = "M";

    /// <summary>The class name for an id: letters, digits and underscores only.</summary>
    public static string ClassNameFor(string id)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(id);
        var name = new StringBuilder("C_");
        foreach (var character in id)
            _ = name.Append(char.IsAsciiLetterOrDigit(character) ? character : '_');
        return name.ToString();
    }

    public static ParityCase OneLine(
        string id,
        string group,
        string category,
        ImmutableArray<ParityType> parameters,
        ParityType returnType,
        string expression,
        bool canTrap = false,
        ImmutableArray<ParityDomain?> domains = default)
    {
        var className = ClassNameFor(id);
        var names = parameters.Select((_, index) => ParameterName(index));
        var declaration = string.Join(
            ", ",
            parameters.Zip(names, static (type, name) => ParityTypes.Keyword(type) + " " + name));
        var source = string.Create(
            CultureInfo.InvariantCulture,
            $"namespace {Namespace};\n\npublic static class {className}\n{{\n    public static {ParityTypes.Keyword(returnType)} {MethodName}({declaration}) => {expression};\n}}\n");
        return new ParityCase(id, group, category, source, Namespace + "." + className, MethodName, parameters, returnType, canTrap)
        {
            Domains = domains.IsDefault ? [] : domains,
        };
    }

    public static string ParameterName(int index) => ((char)('a' + index)).ToString();
}
