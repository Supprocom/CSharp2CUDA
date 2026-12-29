using System.Buffers;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA.Emission;

internal sealed class CudaCppBodyEmitter(
    CudaSourcePathMapper? sourceMapper,
    bool emitLineDirectives,
    int initialChunkCapacity)
{
    private const int CachedIndentLevels = 32;
    private const int MinChunkCapacity = 4096;
    private const int MaxChunkCapacity = 524288;
    private static readonly string IndentSpaces = new(' ', CachedIndentLevels * 4);
    private readonly int chunkInitialCapacity = Math.Clamp(
        initialChunkCapacity,
        MinChunkCapacity,
        MaxChunkCapacity);
    private char[] buffer = [];
    private int offset;
    private int bodyStart;
    private List<char[]>? retiredChunks;
    private LoopEmissionContext[]? loops;
    private int loopDepth;
    private int indentation;
    private bool emittedArrayView;
    // The C# line of the statement being written, and the line the preprocessor gives the next generated line.
    private int currentLine;
    private string? currentDirectiveSuffix;
    private int assumedLine;
    private string? assumedDirectiveSuffix;
    private Location? lastLocation;
    private int lastMappedLine;
    private string? lastMappedDirectiveSuffix;
    private TextSpan lastMappedSpan;
    private bool hasLastMappedSpan;
    private SyntaxTree? lastTree;
    private bool lastTreeIsSimple;
    private TextLineCollection? lastTreeLines;
    private int lastTreeLineCount;
    private string? lastTreeDirectiveSuffix;
    private int lastLineIndex = -1;
    private int lastLineStart;
    private int lastLineEnd;
    private int nextLineEnd;

    public CudaBodyEmission Emit(CudaFunctionBodyIr body, bool checkArrayViews)
    {
        loopDepth = 0;
        indentation = 0;
        emittedArrayView = false;
        currentLine = 0;
        currentDirectiveSuffix = null;
        assumedLine = 0;
        assumedDirectiveSuffix = null;

        PrepareForBody(body);
        EmitStatement(body.Body);

        var trimmedEnd = offset;
        while (trimmedEnd > bodyStart && buffer[trimmedEnd - 1] is '\r' or '\n')
            trimmedEnd--;
        offset = trimmedEnd;
        var bodyLength = trimmedEnd - bodyStart;
        if (bodyLength == 0)
            return new CudaBodyEmission(ReadOnlyMemory<char>.Empty, false);

        var usesArrayViews = checkArrayViews &&
            (emittedArrayView ||
                buffer.AsSpan(bodyStart, bodyLength).Contains("array_view<".AsSpan(), StringComparison.Ordinal));
        return new CudaBodyEmission(buffer.AsMemory(bodyStart, bodyLength), usesArrayViews);
    }

    public void Release()
    {
        if (buffer.Length > 0)
        {
            ArrayPool<char>.Shared.Return(buffer);
            buffer = [];
        }
        if (retiredChunks is not null)
        {
            foreach (ref readonly var chunk in CollectionsMarshal.AsSpan(retiredChunks))
                ArrayPool<char>.Shared.Return(chunk);
            retiredChunks.Clear();
        }
        offset = 0;
        bodyStart = 0;
    }

    private void PrepareForBody(CudaFunctionBodyIr body)
    {
        var estimatedCapacity = Math.Max(
            256,
            Math.Min(body.Body.Statements.Length, 16384) * (emitLineDirectives ? 128 : 80));
        if (buffer.Length == 0)
        {
            buffer = ArrayPool<char>.Shared.Rent(Math.Max(chunkInitialCapacity, estimatedCapacity));
            offset = 0;
            bodyStart = 0;
            return;
        }
        if (buffer.Length - offset < estimatedCapacity)
        {
            if (offset == 0)
            {
                var next = ArrayPool<char>.Shared.Rent(estimatedCapacity);
                ArrayPool<char>.Shared.Return(buffer);
                buffer = next;
            }
            else
            {
                var nextChunk = buffer.Length <= MaxChunkCapacity / 2
                    ? Math.Max(chunkInitialCapacity, buffer.Length * 2)
                    : MaxChunkCapacity;
                var next = ArrayPool<char>.Shared.Rent(Math.Max(estimatedCapacity, nextChunk));
                retiredChunks ??= [];
                retiredChunks.Add(buffer);
                buffer = next;
                offset = 0;
            }
        }
        bodyStart = offset;
    }

    private void EmitStatement(CudaStatementIr statement)
    {
        if (emitLineDirectives)
        {
            EmitStatementWithLocation(statement);
            return;
        }
        EmitStatementCore(statement);
    }

    private void EmitStatementWithLocation(CudaStatementIr statement)
    {
        var enclosingLine = currentLine;
        var enclosingDirectiveSuffix = currentDirectiveSuffix;
        if (statement is not CudaStatementGroupIr)
            EmitLocation(statement.Location);
        EmitStatementCore(statement);
        // What the enclosing statement writes after this one, such as a closing brace, is its own again.
        currentLine = enclosingLine;
        currentDirectiveSuffix = enclosingDirectiveSuffix;
    }

    private void EmitStatementCore(CudaStatementIr statement)
    {
        switch (statement)
        {
            case CudaExpressionStatementIr expression:
                EmitExpressionStatement(expression);
                break;
            case CudaVariableDeclarationStatementIr declaration:
                EmitVariableDeclaration(declaration);
                break;
            case CudaIfStatementIr conditional:
                EmitIf(conditional);
                break;
            case CudaBlockStatementIr block:
                EmitBlock(block);
                break;
            case CudaReturnStatementIr returned:
                EmitReturn(returned);
                break;
            case CudaForStatementIr loop:
                EmitFor(loop);
                break;
            case CudaStatementGroupIr group:
                foreach (var item in group.Statements)
                    EmitStatement(item);
                break;
            case CudaWhileStatementIr loop:
                EmitWhile(loop);
                break;
            case CudaBreakStatementIr:
                WriteIndentedLine("break;");
                break;
            case CudaContinueStatementIr:
                EmitContinue();
                break;
            case CudaSwitchStatementIr selection:
                EmitSwitch(selection);
                break;
            case CudaDoWhileStatementIr loop:
                EmitDoWhile(loop);
                break;
            case CudaFixedArrayDeclarationStatementIr array:
                EmitFixedArray(array);
                break;
            case CudaStorageDeclarationStatementIr storage:
                EmitStorage(storage);
                break;
            default:
                EmitControlTransfer(statement);
                break;
        }
    }

    private void EmitControlTransfer(CudaStatementIr statement)
    {
        switch (statement)
        {
            case CudaGotoStatementIr branch:
                WriteIndentedParts("goto ", branch.Label, ";");
                break;
            case CudaLabelStatementIr label:
                WriteIndentedParts(ReadOnlySpan<char>.Empty, label.Label, ":;");
                break;
            case CudaEmptyStatementIr:
                WriteIndentedCharLine(';');
                break;
            case CudaTrapStatementIr:
                WriteIndentedLine("asm volatile(\"trap;\");");
                break;
            default:
                throw new InvalidOperationException(
                    $"Unknown CUDA statement IR '{statement.GetType().Name}'.");
        }
    }

    private void EmitExpressionStatement(CudaExpressionStatementIr expression)
    {
        var expr = expression.Expression;
        if (!expr.Prefix.IsEmpty)
            EmitPrefix(expr);
        WriteIndentedParts(ReadOnlySpan<char>.Empty, expr.Value.Code, ";");
    }

    private void EmitVariableDeclaration(CudaVariableDeclarationStatementIr declaration)
    {
        if (emitLineDirectives)
            EmitLineDirectiveIfNeeded(advanceLine: true);
        var indentCount = indentation * 4;
        var typeName = declaration.TypeName;
        var name = declaration.Name;
        var initializerCode = declaration.Initializer?.Code;
        var needed = indentCount +
            (declaration.IsConst ? 6 : 0) +
            typeName.Length + 1 + name.Length +
            (initializerCode is not null ? 3 + initializerCode.Length : 0) +
            2;
        if (needed > buffer.Length - offset)
            Grow(needed);

        var buf = buffer;
        var pos = offset;
        WriteIndentSpacesUnchecked(buf, ref pos, indentCount);
        if (declaration.IsConst)
        {
            "const ".AsSpan().CopyTo(buf.AsSpan(pos));
            pos += 6;
        }
        typeName.AsSpan().CopyTo(buf.AsSpan(pos));
        pos += typeName.Length;
        buf[pos++] = ' ';
        name.AsSpan().CopyTo(buf.AsSpan(pos));
        pos += name.Length;
        if (initializerCode is not null)
        {
            buf[pos++] = ' ';
            buf[pos++] = '=';
            buf[pos++] = ' ';
            initializerCode.AsSpan().CopyTo(buf.AsSpan(pos));
            pos += initializerCode.Length;
        }
        buf[pos++] = ';';
        buf[pos++] = '\n';
        offset = pos;
    }

    private void EmitArrayBinding(CudaFixedArrayDeclarationStatementIr array, string bindingName)
    {
        WriteIndent();
        switch (array.BindingKind)
        {
            case CudaFixedArrayBindingKind.Pointer:
                Append(array.ElementTypeName);
                Append("* ");
                Append(bindingName);
                Append(" = ");
                Append(array.Name);
                break;
            case CudaFixedArrayBindingKind.WritableView:
                emittedArrayView = true;
                Append("csharp2cuda_array_view<");
                Append(array.ElementTypeName);
                Append("> ");
                Append(bindingName);
                Append('(');
                Append(array.Name);
                Append(", ");
                AppendInt(array.Length);
                Append(", false)");
                break;
            case CudaFixedArrayBindingKind.ReadOnlyView:
                emittedArrayView = true;
                Append("csharp2cuda_readonly_array_view<");
                Append(array.ElementTypeName);
                Append("> ");
                Append(bindingName);
                Append('(');
                Append(array.Name);
                Append(", ");
                AppendInt(array.Length);
                Append(", false)");
                break;
            default:
                throw new InvalidOperationException(
                    $"Unknown fixed-array binding '{array.BindingKind}'.");
        }
        WriteLine(';');
    }

    private void EmitFixedArray(CudaFixedArrayDeclarationStatementIr array)
    {
        WriteIndent();

        if (array.IsConst)
            Append("const ");

        Append(array.ElementTypeName);
        Append(' ');
        Append(array.Name);
        Append('[');
        AppendInt(array.Length);
        Append(']');

        if (!array.Initializers.IsEmpty)
        {
            Append(" = { ");
            for (var index = 0; index < array.Initializers.Length; index++)
            {
                if (index > 0)
                    Append(", ");
                Append(array.Initializers[index].Code);
            }
            Append(" }");
        }
        else if (array.ZeroInitialize)
        {
            Append(" = {}");
        }

        WriteLine(';');

        if (array.BindingName is { } bindingName)
            EmitArrayBinding(array, bindingName);
    }

    private void EmitBlock(CudaBlockStatementIr block)
    {
        WriteIndentedCharLine('{');
        indentation++;
        foreach (var statement in block.Statements)
            EmitStatement(statement);
        indentation--;
        WriteIndentedCharLine('}');
    }

    private void EmitStorage(CudaStorageDeclarationStatementIr storage)
    {
        WriteIndent();
        switch (storage.Kind)
        {
            case CudaStorageKind.SharedScalar:
                Append("__shared__ ");
                Append(storage.ElementTypeName);
                Append(' ');
                Append(storage.Name);
                break;
            case CudaStorageKind.SharedArray:
                Append("__shared__ ");
                Append(storage.ElementTypeName);
                Append(' ');
                Append(storage.Name);
                Append('[');
                AppendInt(storage.Length);
                Append(']');
                break;
            case CudaStorageKind.DynamicSharedBytes:
                Append("extern __shared__ __align__(");
                AppendInt(storage.Alignment);
                Append(") unsigned char ");
                Append(storage.Name);
                Append("[]");
                break;
            case CudaStorageKind.DynamicSharedArray:
                Append("extern __shared__ ");
                Append(storage.ElementTypeName);
                Append(' ');
                Append(storage.Name);
                Append("[]");
                break;
            default:
                throw new InvalidOperationException(
                    $"Unknown CUDA storage kind '{storage.Kind}'.");
        }
        WriteLine(';');
    }

    private void EmitIf(CudaIfStatementIr conditional)
    {
        if (!conditional.Condition.Prefix.IsEmpty)
            EmitPrefix(conditional.Condition);
        WriteIndentedParts("if (", conditional.Condition.Value.Code, ")");
        EmitEmbeddedStatement(conditional.WhenTrue);
        if (conditional.WhenFalse is null)
            return;
        WriteIndentedLine("else");
        EmitEmbeddedStatement(conditional.WhenFalse);
    }

    private void EmitWhile(CudaWhileStatementIr loop)
    {
        EmitUnroll(loop.Unroll);
        WriteIndentedLine("while (true)");
        WriteIndentedCharLine('{');
        indentation++;
        if (!loop.Condition.Prefix.IsEmpty)
            EmitPrefix(loop.Condition);
        WriteIndentedParts("if (!(", loop.Condition.Value.Code, "))");
        indentation++;
        WriteIndentedLine("break;");
        indentation--;
        PushLoop(null);
        EmitStatement(loop.Body);
        PopLoop();
        indentation--;
        WriteIndentedCharLine('}');
    }

    private void EmitDoWhile(CudaDoWhileStatementIr loop)
    {
        EmitUnroll(loop.Unroll);
        WriteIndentedLine("while (true)");
        WriteIndentedCharLine('{');
        indentation++;
        PushLoop(loop.ContinueLabel);
        EmitStatement(loop.Body);
        if (PopLoopUsed())
            WriteIndentedParts(ReadOnlySpan<char>.Empty, loop.ContinueLabel, ":");
        if (!loop.Condition.Prefix.IsEmpty)
            EmitPrefix(loop.Condition);
        WriteIndentedParts("if (!(", loop.Condition.Value.Code, "))");
        indentation++;
        WriteIndentedLine("break;");
        indentation -= 2;
        WriteIndentedCharLine('}');
    }

    private void EmitFor(CudaForStatementIr loop)
    {
        WriteIndentedCharLine('{');
        indentation++;
        foreach (var initializer in loop.Initializers)
            EmitStatement(initializer);
        EmitUnroll(loop.Unroll);
        WriteIndentedLine("while (true)");
        WriteIndentedCharLine('{');
        indentation++;
        if (loop.Condition is not null)
        {
            if (!loop.Condition.Prefix.IsEmpty)
                EmitPrefix(loop.Condition);
            WriteIndentedParts("if (!(", loop.Condition.Value.Code, "))");
            indentation++;
            WriteIndentedLine("break;");
            indentation--;
        }

        PushLoop(loop.ContinueLabel);
        EmitStatement(loop.Body);
        var continueUsed = PopLoopUsed();
        if (continueUsed)
            WriteIndentedParts(ReadOnlySpan<char>.Empty, loop.ContinueLabel, ":");
        foreach (var incrementor in loop.Incrementors)
        {
            if (!incrementor.Prefix.IsEmpty)
                EmitPrefix(incrementor);
            WriteIndentedParts(ReadOnlySpan<char>.Empty, incrementor.Value.Code, ";");
        }
        if (continueUsed && loop.Incrementors.IsEmpty)
            WriteIndentedCharLine(';');
        indentation--;
        WriteIndentedCharLine('}');
        indentation--;
        WriteIndentedCharLine('}');
    }

    private void EmitSwitch(CudaSwitchStatementIr selection)
    {
        if (!selection.Value.Prefix.IsEmpty)
            EmitPrefix(selection.Value);
        WriteIndentedParts("switch (", selection.Value.Value.Code, ")");
        WriteIndentedCharLine('{');
        indentation++;
        var switchLine = currentLine;
        var switchDirectiveSuffix = currentDirectiveSuffix;
        foreach (var section in selection.Sections)
        {
            if (emitLineDirectives)
                EmitLocation(section.Location);
            foreach (var label in section.Labels)
            {
                if (label is null)
                {
                    WriteIndentedLine("default:");
                    continue;
                }
                WriteIndentedParts("case ", label, ":");
            }
            indentation++;
            foreach (var statement in section.Statements)
                EmitStatement(statement);
            indentation--;
        }
        currentLine = switchLine;
        currentDirectiveSuffix = switchDirectiveSuffix;
        indentation--;
        WriteIndentedCharLine('}');
    }

    private void EmitReturn(CudaReturnStatementIr returned)
    {
        if (returned.Expression is null)
        {
            WriteIndentedLine("return;");
            return;
        }
        if (!returned.Expression.Prefix.IsEmpty)
            EmitPrefix(returned.Expression);
        WriteIndentedParts("return ", returned.Expression.Value.Code, ";");
    }

    private void EmitContinue()
    {
        ref var context = ref loops![loopDepth - 1];
        if (context.Label is null)
        {
            WriteIndentedLine("continue;");
            return;
        }
        context.Used = true;
        WriteIndentedParts("goto ", context.Label, ";");
    }

    private void EmitPrefix(CudaExpressionIr expression)
    {
        foreach (var statement in expression.Prefix)
            EmitStatement(statement);
    }

    private void EmitEmbeddedStatement(CudaStatementIr statement)
    {
        if (statement is CudaBlockStatementIr)
        {
            EmitStatement(statement);
            return;
        }

        WriteIndentedCharLine('{');
        indentation++;
        EmitStatement(statement);
        indentation--;
        WriteIndentedCharLine('}');
    }

    private void EmitUnroll(CudaUnrollPragma? unroll)
    {
        if (unroll is not { } pragma)
            return;
        if (emitLineDirectives)
            EmitLineDirectiveIfNeeded(advanceLine: false);
        WriteIndentSpaces();
        Append("#pragma unroll");
        if (pragma.Count is { } count)
        {
            Append(' ');
            AppendInt(count);
        }
        Append('\n');
    }

    private void WriteIndentedCharLine(char character)
    {
        if (emitLineDirectives)
            EmitLineDirectiveIfNeeded(advanceLine: true);
        var indentCount = indentation * 4;
        var needed = indentCount + 2;
        if (needed > buffer.Length - offset)
            Grow(needed);
        var buf = buffer;
        var pos = offset;
        WriteIndentSpacesUnchecked(buf, ref pos, indentCount);
        buf[pos++] = character;
        buf[pos++] = '\n';
        offset = pos;
    }

    private void WriteIndentedLine(ReadOnlySpan<char> text)
    {
        if (emitLineDirectives)
            EmitLineDirectiveIfNeeded(advanceLine: true);
        var indentCount = indentation * 4;
        var needed = indentCount + text.Length + 1;
        if (needed > buffer.Length - offset)
            Grow(needed);
        var buf = buffer;
        var pos = offset;
        WriteIndentSpacesUnchecked(buf, ref pos, indentCount);
        text.CopyTo(buf.AsSpan(pos));
        pos += text.Length;
        buf[pos++] = '\n';
        offset = pos;
    }

    private void WriteIndentedParts(ReadOnlySpan<char> prefix, string value, ReadOnlySpan<char> suffix)
    {
        if (emitLineDirectives)
            EmitLineDirectiveIfNeeded(advanceLine: true);
        var indentCount = indentation * 4;
        var needed = indentCount + prefix.Length + value.Length + suffix.Length + 1;
        if (needed > buffer.Length - offset)
            Grow(needed);
        var buf = buffer;
        var pos = offset;
        WriteIndentSpacesUnchecked(buf, ref pos, indentCount);
        if (!prefix.IsEmpty)
        {
            prefix.CopyTo(buf.AsSpan(pos));
            pos += prefix.Length;
        }
        if (value.Length > 0)
        {
            value.AsSpan().CopyTo(buf.AsSpan(pos));
            pos += value.Length;
        }
        if (!suffix.IsEmpty)
        {
            suffix.CopyTo(buf.AsSpan(pos));
            pos += suffix.Length;
        }
        buf[pos++] = '\n';
        offset = pos;
    }

    private void WriteIndent()
    {
        if (emitLineDirectives)
            EmitLineDirectiveIfNeeded(advanceLine: true);
        WriteIndentSpaces();
    }

    private void WriteIndentSpaces()
    {
        var count = indentation * 4;
        if (count == 0)
            return;
        if (count > buffer.Length - offset)
            Grow(count);
        var pos = offset;
        WriteIndentSpacesUnchecked(buffer, ref pos, count);
        offset = pos;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteIndentSpacesUnchecked(char[] buf, ref int pos, int count)
    {
        if (count == 0)
            return;
        if (count <= IndentSpaces.Length)
            IndentSpaces.AsSpan(0, count).CopyTo(buf.AsSpan(pos));
        else
            buf.AsSpan(pos, count).Fill(' ');
        pos += count;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void EmitLocation(Location location)
    {
        if (ReferenceEquals(location, Location.None))
            return;
        if (ReferenceEquals(location, lastLocation))
        {
            if (lastMappedDirectiveSuffix is not null)
            {
                currentLine = lastMappedLine;
                currentDirectiveSuffix = lastMappedDirectiveSuffix;
            }
            return;
        }
        ResolveNewLocation(location);
    }

    private void ResolveNewLocation(Location location)
    {
        lastLocation = location;
        if (location.SourceTree is not { } tree)
        {
            lastMappedLine = 0;
            lastMappedDirectiveSuffix = null;
            hasLastMappedSpan = false;
            return;
        }
        if (!ReferenceEquals(tree, lastTree))
            SwitchTree(tree);
        if (lastTreeIsSimple)
        {
            if (lastTreeDirectiveSuffix is not { } directiveSuffix || lastTreeLines is not { } lines)
            {
                lastMappedLine = 0;
                lastMappedDirectiveSuffix = null;
                return;
            }
            var resolvedLine = ResolveSimpleLineIndex(lines, location.SourceSpan.Start) + 1;
            lastMappedLine = resolvedLine;
            lastMappedDirectiveSuffix = directiveSuffix;
            currentLine = resolvedLine;
            currentDirectiveSuffix = directiveSuffix;
            return;
        }
        ResolveLineMappedLocation(location);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void ResolveLineMappedLocation(Location location)
    {
        var span = location.SourceSpan;
        if (hasLastMappedSpan && span == lastMappedSpan)
        {
            if (lastMappedDirectiveSuffix is not null)
            {
                currentLine = lastMappedLine;
                currentDirectiveSuffix = lastMappedDirectiveSuffix;
            }
            return;
        }
        lastMappedSpan = span;
        hasLastMappedSpan = true;
        if (sourceMapper!.TryMapLineMappedLocation(location, out var mappedLine, out var mappedSuffix))
        {
            lastMappedLine = mappedLine;
            lastMappedDirectiveSuffix = mappedSuffix;
            currentLine = mappedLine;
            currentDirectiveSuffix = mappedSuffix;
        }
        else
        {
            lastMappedLine = 0;
            lastMappedDirectiveSuffix = null;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void SwitchTree(SyntaxTree tree)
    {
        lastTree = tree;
        lastTreeIsSimple = sourceMapper!.TryGetSimpleTree(
            tree,
            out lastTreeLines,
            out lastTreeDirectiveSuffix);
        lastTreeLineCount = lastTreeLines?.Count ?? 0;
        lastLineIndex = -1;
        lastLineStart = 0;
        lastLineEnd = 0;
        nextLineEnd = 0;
        hasLastMappedSpan = false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int ResolveSimpleLineIndex(TextLineCollection lines, int position)
    {
        if (position >= lastLineStart)
        {
            if (position < lastLineEnd)
                return lastLineIndex;
            if (position < nextLineEnd)
            {
                var nextIndex = lastLineIndex + 1;
                lastLineIndex = nextIndex;
                lastLineStart = lastLineEnd;
                lastLineEnd = nextLineEnd;
                nextLineEnd = nextIndex + 1 < lastTreeLineCount
                    ? lines[nextIndex + 1].EndIncludingLineBreak
                    : 0;
                return nextIndex;
            }
            var step2Index = lastLineIndex + 2;
            if (lastLineIndex >= 0 &&
                step2Index < lastTreeLineCount &&
                position - nextLineEnd < 512)
            {
                var step2End = lines[step2Index].EndIncludingLineBreak;
                if (position < step2End)
                {
                    lastLineIndex = step2Index;
                    lastLineStart = nextLineEnd;
                    lastLineEnd = step2End;
                    nextLineEnd = step2Index + 1 < lastTreeLineCount
                        ? lines[step2Index + 1].EndIncludingLineBreak
                        : 0;
                    return step2Index;
                }
            }
        }
        return ResolveSimpleLineIndexSlow(lines, position);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private int ResolveSimpleLineIndexSlow(TextLineCollection lines, int position)
    {
        var lineIndex = lines.IndexOf(position);
        lastLineIndex = lineIndex;
        var textLine = lines[lineIndex];
        lastLineStart = textLine.Start;
        lastLineEnd = textLine.EndIncludingLineBreak;
        nextLineEnd = lineIndex + 1 < lastTreeLineCount
            ? lines[lineIndex + 1].EndIncludingLineBreak
            : 0;
        return lineIndex;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void WriteLine(char character)
    {
        var pos = offset;
        if (buffer.Length - pos < 2)
        {
            Grow(2);
            pos = offset;
        }
        var buf = buffer;
        buf[pos] = character;
        buf[pos + 1] = '\n';
        offset = pos + 2;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void EmitLineDirectiveIfNeeded(bool advanceLine)
    {
        if (currentDirectiveSuffix is { } wantedSuffix)
        {
            var wantedLine = currentLine;
            if (assumedLine != wantedLine ||
                (!ReferenceEquals(assumedDirectiveSuffix, wantedSuffix) &&
                    !string.Equals(assumedDirectiveSuffix, wantedSuffix, StringComparison.Ordinal)))
            {
                AppendLineDirective(wantedLine, wantedSuffix);
            }
            // Keep assumed == wanted for #pragma unroll so no #line directive separates the pragma from the loop header.
            assumedLine = advanceLine ? wantedLine + 1 : wantedLine;
            assumedDirectiveSuffix = wantedSuffix;
        }
        else if (assumedDirectiveSuffix is not null)
        {
            assumedLine++;
        }
    }

    private void AppendLineDirective(int sourceLine, string directiveSuffix)
    {
        var needed = 6 + 11 + directiveSuffix.Length;
        if (needed > buffer.Length - offset)
            Grow(needed);
        var buf = buffer;
        var pos = offset;
        "#line ".AsSpan().CopyTo(buf.AsSpan(pos));
        pos += 6;
        WriteLineNumberUnchecked(buf, ref pos, sourceLine);
        directiveSuffix.AsSpan().CopyTo(buf.AsSpan(pos));
        pos += directiveSuffix.Length;
        offset = pos;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteLineNumberUnchecked(char[] buf, ref int pos, int sourceLine)
    {
        if ((uint)sourceLine < 10000u)
        {
            var value = (uint)sourceLine;
            if (value >= 1000u)
            {
                var q = value / 1000u;
                buf[pos++] = (char)('0' + q);
                value -= q * 1000u;
                WriteThreeDigitsUnchecked(buf, ref pos, value);
                return;
            }
            if (value >= 100u)
            {
                WriteThreeDigitsUnchecked(buf, ref pos, value);
                return;
            }
            if (value >= 10u)
            {
                var t = value / 10u;
                buf[pos++] = (char)('0' + t);
                value -= t * 10u;
            }
            buf[pos++] = (char)('0' + value);
            return;
        }
        if (sourceLine.TryFormat(buf.AsSpan(pos), out var written, default, CultureInfo.InvariantCulture))
            pos += written;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteThreeDigitsUnchecked(char[] buf, ref int pos, uint value)
    {
        var h = value / 100u;
        value -= h * 100u;
        var t = value / 10u;
        value -= t * 10u;
        buf[pos] = (char)('0' + h);
        buf[pos + 1] = (char)('0' + t);
        buf[pos + 2] = (char)('0' + value);
        pos += 3;
    }

    private void PushLoop(string? label)
    {
        loops ??= new LoopEmissionContext[8];
        if (loopDepth == loops.Length)
            Array.Resize(ref loops, loops.Length * 2);
        loops[loopDepth++] = new LoopEmissionContext(label);
    }

    private void PopLoop() =>
        loops![--loopDepth] = default;

    private bool PopLoopUsed()
    {
        var used = loops![--loopDepth].Used;
        loops[loopDepth] = default;
        return used;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void Grow(int additional)
    {
        var currentLength = offset - bodyStart;
        var needed = checked(currentLength + additional);
        int targetSize;
        if (bodyStart == 0)
        {
            targetSize = buffer.Length <= int.MaxValue / 2
                ? Math.Max(needed, Math.Max(chunkInitialCapacity, buffer.Length * 2))
                : needed;
        }
        else
        {
            var nextChunk = buffer.Length <= MaxChunkCapacity / 2
                ? Math.Max(chunkInitialCapacity, buffer.Length * 2)
                : MaxChunkCapacity;
            targetSize = Math.Max(needed, nextChunk);
        }

        var next = ArrayPool<char>.Shared.Rent(targetSize);
        if (currentLength > 0)
            buffer.AsSpan(bodyStart, currentLength).CopyTo(next.AsSpan());
        if (bodyStart == 0)
        {
            if (buffer.Length > 0)
                ArrayPool<char>.Shared.Return(buffer);
        }
        else
        {
            retiredChunks ??= [];
            retiredChunks.Add(buffer);
        }
        buffer = next;
        offset = currentLength;
        bodyStart = 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Append(char value)
    {
        if (offset == buffer.Length)
            Grow(1);
        buffer[offset++] = value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Append(ReadOnlySpan<char> value)
    {
        if (value.IsEmpty)
            return;
        if (value.Length > buffer.Length - offset)
            Grow(value.Length);
        value.CopyTo(buffer.AsSpan(offset));
        offset += value.Length;
    }

    private void AppendInt(int value)
    {
        if (11 > buffer.Length - offset)
            Grow(11);
        if (value.TryFormat(buffer.AsSpan(offset), out var written, default, CultureInfo.InvariantCulture))
            offset += written;
    }

    private struct LoopEmissionContext(string? label)
    {
        public string? Label { get; } = label;

        public bool Used { get; set; }
    }
}
