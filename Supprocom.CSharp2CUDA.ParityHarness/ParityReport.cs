using System.Globalization;
using System.Text;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>The human-readable table of a run.</summary>
public static class ParityReport
{
    public static string Table(IEnumerable<ParityResult> results)
    {
        ArgumentNullException.ThrowIfNull(results);
        var list = results.ToArray();
        var inv = CultureInfo.InvariantCulture;
        var text = new StringBuilder();
        _ = text.Append(inv, $"{"case",-44} {"inputs",7} {"compared",8} {"mismatch",8} {"nan-diff",8} {"max-ulp",12} {"cpu-threw",9} {"trapped",7}  note\n");
        foreach (var result in list)
        {
            var ulp = result.MaxUlp is { } value ? value.ToString(inv) : "-";
            var note = result.Error is not null ? "ERROR: " + FirstLine(result.Error) : result.InChild ? "child" : string.Empty;
            _ = text.Append(inv, $"{result.CaseId,-44} {result.Inputs,7} {result.Compared,8} {result.Mismatches,8} {result.BothNaNPayloadDiffers,8} {ulp,12} {result.CpuThrew,9} {(result.Trapped ? "yes" : "no"),7}  {note}\n");
        }
        _ = text.Append('\n');
        foreach (var category in list.GroupBy(static item => item.Category, StringComparer.Ordinal))
        {
            _ = text.Append(
                inv,
                $"{category.Key}: {category.Count()} cases, {category.Count(static item => item.Mismatches > 0)} with mismatches, {category.Sum(static item => item.Mismatches)} mismatched inputs, {category.Count(static item => item.Error is not null)} errors, {category.Count(static item => item.Trapped)} trapped\n");
        }
        return text.ToString();
    }

    private static string FirstLine(string text)
    {
        var index = text.IndexOf('\n', StringComparison.Ordinal);
        return index < 0 ? text : text[..index].TrimEnd();
    }
}
