using System.Collections.Concurrent;
using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The translations a test class expects are in Translations/<TestClass>.txt, one entry for each case:
//
//     === case <name>
//     --- C#
//     <the C# of the case>
//     --- CUDA
//     <the CUDA of the developer's code: no #line directives, no library helpers>
//
// "=== frame" with "--- C#" states the C# around every case once: {{C#}} in it is the C# of the case, and {{types}} is
// its section "--- types" where it has one. A case with a section "--- frame" uses "=== frame <that name>" instead.
// Empty lines before the next marker do not count. The library helpers are pinned once, in Translations/Helpers.txt.
// Nothing writes these files.
internal static class CudaTranslationPairs
{
    private static readonly ConcurrentDictionary<string, Dictionary<string, Dictionary<string, string>>> Files =
        new(StringComparer.Ordinal);

    // A theory over these uses every entry of the file.
    public static TheoryData<string> Cases(string testClass) =>
        new(Read(testClass).Keys.Where(static key => key.StartsWith("case ", StringComparison.Ordinal)).Select(static key => key[5..]));

    public static string Source(string testClass, string caseName)
    {
        var entries = Read(testClass);
        var sections = entries["case " + caseName];
        var frame = sections.TryGetValue("frame", out var name) ? "frame " + name : "frame";
        return entries.TryGetValue(frame, out var around)
            ? around["C#"]
                .Replace("{{types}}", sections.GetValueOrDefault("types", string.Empty), StringComparison.Ordinal)
                .Replace("{{C#}}", sections["C#"], StringComparison.Ordinal)
            : sections["C#"];
    }

    public static void AssertPair(string testClass, string caseName, CudaTranspilationOptions? options = null) =>
        AssertCuda(testClass, caseName, CudaTestCompiler.Transpile(Source(testClass, caseName), options));

    public static void AssertCuda(string testClass, string caseName, CudaTranspilationResult result) =>
        AssertText(caseName, "CUDA", Read(testClass)["case " + caseName]["CUDA"], DeveloperCode(CudaTestCompiler.Translated(result)));

    public static void AssertPair(string testClass, string caseName, string csharp, CudaTranspilationResult result)
    {
        ArgumentNullException.ThrowIfNull(csharp);
        ArgumentNullException.ThrowIfNull(result);
        Assert.True(
            result.Succeeded,
            $"{caseName}: the translation was refused." + Environment.NewLine +
            string.Join(Environment.NewLine, result.Diagnostics.Select(static item => item.ToString())));
        var actual = DeveloperCode(result.Source);
        var entry = "=== case " + caseName;
        if (!Read(testClass).TryGetValue("case " + caseName, out var sections))
        {
            Assert.Fail(
                $"{caseName}: Translations/{testClass}.txt has no entry. After checking that the CUDA means what the " +
                $"C# means, add:\n\n{entry}\n--- C#\n{WithoutTrailingEmptyLines(csharp)}\n--- CUDA\n{actual}\n");
        }

        AssertText(caseName, "C#", sections["C#"], WithoutTrailingEmptyLines(csharp));
        AssertText(caseName, "CUDA", sections["CUDA"], actual);
    }

    public static void AssertFrame(string testClass, string csharp)
    {
        ArgumentNullException.ThrowIfNull(csharp);
        Assert.True(Read(testClass).TryGetValue("frame", out var sections), $"Translations/{testClass}.txt has no \"=== frame\".");
        AssertText("frame", "C#", sections!["C#"], WithoutTrailingEmptyLines(csharp));
    }

    // The names are those the test class passes to AssertPair, taken from the same data as its tests.
    public static void AssertEveryPairIsUsed(string testClass, IEnumerable<string> caseNames)
    {
        var used = caseNames.Select(static name => "case " + name).ToHashSet(StringComparer.Ordinal);
        var unused = Read(testClass).Keys
            .Where(key => !string.Equals(key, "frame", StringComparison.Ordinal) && !used.Contains(key))
            .ToArray();
        Assert.True(unused.Length == 0, $"Translations/{testClass}.txt has entries that no case uses: {string.Join(", ", unused)}");
    }

    public static Dictionary<string, Dictionary<string, string>> Read(string testClass) =>
        Files.GetOrAdd(testClass, static name => Parse(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Translations", name + ".txt"), Encoding.UTF8)));

    // Only a helper that is pinned word for word is left out, so a new or changed one stays and fails the pair.
    private static string DeveloperCode(string source)
    {
        var helpers = Read("Helpers").Values.Select(static sections => sections["CUDA"] + "\n\n").ToArray();
        var start = 0;
        while (Array.Find(helpers, helper => source.AsSpan(start).StartsWith(helper, StringComparison.Ordinal)) is { } found)
            start += found.Length;
        return string.Join('\n', source[start..].Split('\n')
            .Where(static line => !line.StartsWith("#line ", StringComparison.Ordinal)));
    }

    private static Dictionary<string, Dictionary<string, string>> Parse(string text)
    {
        var entries = new Dictionary<string, Dictionary<string, string>>(StringComparer.Ordinal);
        Dictionary<string, string>? entry = null;
        string? section = null;
        var lines = new List<string>();
        foreach (var line in text.Split('\n'))
        {
            var startsEntry = line.StartsWith("=== ", StringComparison.Ordinal);
            var startsSection = line.StartsWith("--- ", StringComparison.Ordinal);
            if (!startsEntry && !startsSection)
            {
                lines.Add(line);
                continue;
            }

            if (section is not null)
                entry!.Add(section, WithoutTrailingEmptyLines(string.Join('\n', lines)));
            lines.Clear();
            section = startsSection ? line[4..] : null;
            if (startsEntry)
            {
                entry = new Dictionary<string, string>(StringComparer.Ordinal);
                entries.Add(line[4..], entry);
            }
        }

        if (section is not null)
            entry!.Add(section, WithoutTrailingEmptyLines(string.Join('\n', lines)));
        return entries;
    }

    private static string WithoutTrailingEmptyLines(string text) => text.TrimEnd('\n');

    private static void AssertText(string caseName, string language, string expected, string actual)
    {
        if (string.Equals(expected, actual, StringComparison.Ordinal))
            return;
        var expectedLines = expected.Split('\n');
        var actualLines = actual.Split('\n');
        var index = 0;
        while (index < expectedLines.Length && index < actualLines.Length &&
            string.Equals(expectedLines[index], actualLines[index], StringComparison.Ordinal))
        {
            index++;
        }

        var wanted = index < expectedLines.Length ? expectedLines[index] : "(end of text)";
        var got = index < actualLines.Length ? actualLines[index] : "(end of text)";
        Assert.Fail($"{caseName}: the {language} differs at line {index + 1}.\nexpected: {wanted}\nactual:   {got}\n\n" +
            $"Full actual {language}:\n{actual}\n");
    }
}
