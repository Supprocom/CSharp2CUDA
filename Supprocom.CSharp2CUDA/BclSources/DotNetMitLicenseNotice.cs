using System.Text;

namespace Supprocom.CSharp2CUDA.BclSources;

internal static class DotNetMitLicenseNotice
{
    public const string DotNetRuntimeVersion = "10.0.16";

    public const string HeaderCommentBlock = """
        // ============================================================================
        // Translated .NET Standard Library (BCL) algorithms — MIT License Notice
        // Source: dotnet/runtime (MIT License)
        //
        // The MIT License (MIT)
        //
        // Copyright (c) .NET Foundation and Contributors
        //
        // All rights reserved.
        //
        // Permission is hereby granted, free of charge, to any person obtaining a copy
        // of this software and associated documentation files (the "Software"), to deal
        // in the Software without restriction, including without limitation the rights
        // to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
        // copies of the Software, and to permit persons to whom the Software is
        // furnished to do so, subject to the following conditions:
        //
        // The above copyright notice and this permission notice shall be included in all
        // copies or substantial portions of the Software.
        //
        // THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
        // IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
        // FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
        // AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
        // LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
        // OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
        // SOFTWARE.
        // ============================================================================
        """;

    public const string MuslScaleBAttributionComment = """
        // ScaleB follows .NET Math.ScaleB / MathF.ScaleB (MIT, .NET Foundation),
        // based on musl scalbln / scalblnf under the MIT License above:
        // Copyright (c) 2005-2020 Rich Felker, et al.
        """;

    public const string AmdILogBAttributionComment = """
        // ILogB follows .NET Math.ILogB / MathF.ILogB (MIT, .NET Foundation),
        // based on amd/aocl-libm-ose ilogb / ilogbf (BSD-3-Clause):
        //
        // Copyright (C) 2008-2022 Advanced Micro Devices, Inc. All rights reserved.
        //
        // Redistribution and use in source and binary forms, with or without modification,
        // are permitted provided that the following conditions are met:
        // 1. Redistributions of source code must retain the above copyright notice,
        //    this list of conditions and the following disclaimer.
        // 2. Redistributions in binary form must reproduce the above copyright notice,
        //    this list of conditions and the following disclaimer in the documentation
        //    and/or other materials provided with the distribution.
        // 3. Neither the name of the copyright holder nor the names of its contributors
        //    may be used to endorse or promote products derived from this software without
        //    specific prior written permission.
        //
        // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
        // ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO THE IMPLIED
        // WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
        // IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
        // INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
        // BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA,
        // OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
        // WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
        // ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
        // POSSIBILITY OF SUCH DAMAGE.
        """;

    public static string NormalizeNewLines(string text, string newLine = "\n")
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(newLine);

        var normalized = text.Replace("\r\n", "\n", StringComparison.Ordinal);
        return string.Equals(newLine, "\n", StringComparison.Ordinal)
            ? normalized
            : normalized.Replace("\n", newLine, StringComparison.Ordinal);
    }

    public static string FormatSectionHeader(string componentSummary, string newLine = "\n")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(componentSummary);
        ArgumentNullException.ThrowIfNull(newLine);

        var builder = new StringBuilder();
        builder.Append(NormalizeNewLines(HeaderCommentBlock, newLine));
        builder.Append(newLine);
        builder.Append("// Component: ").Append(componentSummary);
        return builder.ToString();
    }

    public static string FormatCompleteNotice(
        bool includesScaleB,
        bool includesILogB,
        string newLine = "\n")
    {
        ArgumentNullException.ThrowIfNull(newLine);

        var builder = new StringBuilder();
        builder.Append(NormalizeNewLines(HeaderCommentBlock, newLine));
        if (includesScaleB)
        {
            builder.Append(newLine);
            builder.Append(NormalizeNewLines(MuslScaleBAttributionComment, newLine));
        }

        if (includesILogB)
        {
            builder.Append(newLine);
            builder.Append(NormalizeNewLines(AmdILogBAttributionComment, newLine));
        }

        return builder.ToString();
    }
}
