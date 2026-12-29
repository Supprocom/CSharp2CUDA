using System.Buffers;
using System.Globalization;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA.Emission;

internal sealed class CudaCppBodyEmitter(
    CudaSourcePathMapper sourceMapper,
    bool emitLineDirectives)
{
    private const int CachedIndentLevels = 32;
    private const int MinimumBufferCapacity = 4096;
    private static readonly string IndentSpaces = new(' ', CachedIndentLevels * 4);
    private char[] buffer = [];
    private int length;
    private LoopEmissionContext[] loops = new LoopEmissionContext[8];
    private int loopDepth;
    private int indentation;
    // The C# line of the statement being written, and the line the preprocessor gives the next generated line.
    private CudaMappedLocation? current;
    private CudaMappedLocation? assumed;
    private Location? lastLocation;
    private CudaMappedLocation? lastMapped;

    public CudaBodyEmission Emit(CudaFunctionBodyIr body, bool checkArrayViews)
    {
        length = 0;
        loopDepth = 0;
        indentation = 0;
        current = null;
        assumed = null;

        var estimatedCapacity = Math.Max(
            MinimumBufferCapacity,
            Math.Min(body.Body.Statements.Length, 16384) * (emitLineDirectives ? 128 : 80));
        EnsureBufferCapacity(estimatedCapacity);

        EmitStatement(body.Body);
        var trimmedLength = length;
        while (trimmedLength > 0 && buffer[trimmedLength - 1] is '\r' or '\n')
            trimmedLength--;
        if (trimmedLength == 0)
            return new CudaBodyEmission(string.Empty, false);

        ReadOnlySpan<char> span = buffer.AsSpan(0, trimmedLength);
        var usesArrayViews = checkArrayViews &&
            span.Contains("array_view<".AsSpan(), StringComparison.Ordinal);
        return new CudaBodyEmission(new string(span), usesArrayViews);
    }

    public void Release()
    {
        if (buffer.Length > 0)
        {
            ArrayPool<char>.Shared.Return(buffer);
            buffer = [];
        }
    }

    private void EmitStatement(CudaStatementIr statement)
    {
        var enclosing = current;
        if (statement is not CudaStatementGroupIr)
            EmitLocation(statement.Location);
        switch (statement)
        {
            case CudaBlockStatementIr block:
                EmitBlock(block);
                break;
            case CudaStatementGroupIr group:
                foreach (var item in group.Statements)
                    EmitStatement(item);
                break;
            case CudaVariableDeclarationStatementIr declaration:
                EmitVariableDeclaration(declaration);
                break;
            case CudaFixedArrayDeclarationStatementIr array:
                EmitFixedArray(array);
                break;
            case CudaStorageDeclarationStatementIr storage:
                EmitStorage(storage);
                break;
            case CudaExpressionStatementIr expression:
                EmitPrefix(expression.Expression);
                WriteIndent();
                Append(expression.Expression.Value.Code);
                WriteLine(';');
                break;
            case CudaIfStatementIr conditional:
                EmitIf(conditional);
                break;
            case CudaWhileStatementIr loop:
                EmitWhile(loop);
                break;
            case CudaDoWhileStatementIr loop:
                EmitDoWhile(loop);
                break;
            case CudaForStatementIr loop:
                EmitFor(loop);
                break;
            case CudaSwitchStatementIr selection:
                EmitSwitch(selection);
                break;
            case CudaReturnStatementIr returned:
                EmitReturn(returned);
                break;
            case CudaBreakStatementIr or CudaGotoStatementIr or CudaLabelStatementIr or
                CudaContinueStatementIr or CudaEmptyStatementIr or CudaTrapStatementIr:
                EmitControlTransfer(statement);
                break;
            default:
                throw new InvalidOperationException(
                    $"Unknown CUDA statement IR '{statement.GetType().Name}'.");
        }
        // What the enclosing statement writes after this one, such as a closing brace, is its own again.
        current = enclosing;
    }

    private void EmitControlTransfer(CudaStatementIr statement)
    {
        switch (statement)
        {
            case CudaBreakStatementIr:
                WriteIndentedLine("break;");
                break;
            case CudaGotoStatementIr branch:
                WriteIndent();
                Append("goto ");
                Append(branch.Label);
                WriteLine(';');
                break;
            case CudaLabelStatementIr label:
                WriteIndent();
                Append(label.Label);
                WriteLine(":;");
                break;
            case CudaContinueStatementIr:
                EmitContinue();
                break;
            case CudaEmptyStatementIr:
                WriteIndentedLine(";");
                break;
            case CudaTrapStatementIr:
                WriteIndentedLine("asm volatile(\"trap;\");");
                break;
            default:
                throw new InvalidOperationException($"Invalid CUDA control IR '{statement.GetType().Name}'.");
        }
    }

    private void EmitVariableDeclaration(CudaVariableDeclarationStatementIr declaration)
    {
        WriteIndent();

        if (declaration.IsConst)
            Append("const ");

        Append(declaration.TypeName);
        Append(' ');
        Append(declaration.Name);

        if (declaration.Initializer is not null)
        {
            Append(" = ");
            Append(declaration.Initializer.Code);
        }

        WriteLine(';');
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
        WriteIndentedLine("{");
        indentation++;
        foreach (var statement in block.Statements)
            EmitStatement(statement);
        indentation--;
        WriteIndentedLine("}");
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
        EmitPrefix(conditional.Condition);
        WriteIndent();
        Append("if (");
        Append(conditional.Condition.Value.Code);
        WriteLine(')');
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
        WriteIndentedLine("{");
        indentation++;
        EmitPrefix(loop.Condition);
        WriteIndent();
        Append("if (!(");
        Append(loop.Condition.Value.Code);
        WriteLine("))");
        indentation++;
        WriteIndentedLine("break;");
        indentation--;
        PushLoop(null);
        EmitStatement(loop.Body);
        PopLoop();
        indentation--;
        WriteIndentedLine("}");
    }

    private void EmitDoWhile(CudaDoWhileStatementIr loop)
    {
        EmitUnroll(loop.Unroll);
        WriteIndentedLine("while (true)");
        WriteIndentedLine("{");
        indentation++;
        PushLoop(loop.ContinueLabel);
        EmitStatement(loop.Body);
        var continueUsed = PopLoopUsed();
        if (continueUsed)
        {
            WriteIndent();
            Append(loop.ContinueLabel);
            WriteLine(':');
        }
        EmitPrefix(loop.Condition);
        WriteIndent();
        Append("if (!(");
        Append(loop.Condition.Value.Code);
        WriteLine("))");
        indentation++;
        WriteIndentedLine("break;");
        indentation--;
        indentation--;
        WriteIndentedLine("}");
    }

    private void EmitFor(CudaForStatementIr loop)
    {
        WriteIndentedLine("{");
        indentation++;
        foreach (var initializer in loop.Initializers)
            EmitStatement(initializer);
        EmitUnroll(loop.Unroll);
        WriteIndentedLine("while (true)");
        WriteIndentedLine("{");
        indentation++;
        if (loop.Condition is not null)
        {
            EmitPrefix(loop.Condition);
            WriteIndent();
            Append("if (!(");
            Append(loop.Condition.Value.Code);
            WriteLine("))");
            indentation++;
            WriteIndentedLine("break;");
            indentation--;
        }

        PushLoop(loop.ContinueLabel);
        EmitStatement(loop.Body);
        var continueUsed = PopLoopUsed();
        if (continueUsed)
        {
            WriteIndent();
            Append(loop.ContinueLabel);
            WriteLine(':');
        }
        foreach (var incrementor in loop.Incrementors)
        {
            EmitPrefix(incrementor);
            WriteIndent();
            Append(incrementor.Value.Code);
            WriteLine(';');
        }
        if (continueUsed && loop.Incrementors.IsEmpty)
            WriteIndentedLine(";");
        indentation--;
        WriteIndentedLine("}");
        indentation--;
        WriteIndentedLine("}");
    }

    private void EmitSwitch(CudaSwitchStatementIr selection)
    {
        EmitPrefix(selection.Value);
        WriteIndent();
        Append("switch (");
        Append(selection.Value.Value.Code);
        WriteLine(')');
        WriteIndentedLine("{");
        indentation++;
        var switchLine = current;
        foreach (var section in selection.Sections)
        {
            EmitLocation(section.Location);
            foreach (var label in section.Labels)
            {
                if (label is null)
                {
                    WriteIndentedLine("default:");
                    continue;
                }
                WriteIndent();
                Append("case ");
                Append(label);
                WriteLine(':');
            }
            indentation++;
            foreach (var statement in section.Statements)
                EmitStatement(statement);
            indentation--;
        }
        current = switchLine;
        indentation--;
        WriteIndentedLine("}");
    }

    private void EmitReturn(CudaReturnStatementIr returned)
    {
        if (returned.Expression is null)
        {
            WriteIndentedLine("return;");
            return;
        }
        EmitPrefix(returned.Expression);
        WriteIndent();
        Append("return ");
        Append(returned.Expression.Value.Code);
        WriteLine(';');
    }

    private void EmitContinue()
    {
        ref var context = ref loops[loopDepth - 1];
        if (context.Label is null)
        {
            WriteIndentedLine("continue;");
            return;
        }
        context.Used = true;
        WriteIndent();
        Append("goto ");
        Append(context.Label);
        WriteLine(';');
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

        WriteIndentedLine("{");
        indentation++;
        EmitStatement(statement);
        indentation--;
        WriteIndentedLine("}");
    }

    private void EmitUnroll(CudaUnrollPragma? unroll)
    {
        if (unroll is not { } pragma)
            return;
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

    private void WriteIndentedLine(string text)
    {
        WriteIndent();
        Append(text);
        Append('\n');
    }

    private void WriteIndent()
    {
        EmitLineDirectiveIfNeeded(advanceLine: true);
        WriteIndentSpaces();
    }

    private void WriteIndentSpaces()
    {
        var count = indentation * 4;
        if (count == 0)
            return;
        if (count <= IndentSpaces.Length)
            Append(IndentSpaces.AsSpan(0, count));
        else
            AppendRepeat(' ', count);
    }

    private void EmitLocation(Location location)
    {
        if (!emitLineDirectives || location == Location.None)
            return;
        if (ReferenceEquals(location, lastLocation))
        {
            if (lastMapped is { } cached)
                current = cached;
            return;
        }
        var mapped = sourceMapper.Map(location);
        lastLocation = location;
        lastMapped = mapped;
        if (mapped is { } resolved)
            current = resolved;
    }

    private void WriteLine(char character)
    {
        Append(character);
        Append('\n');
    }

    private void WriteLine(string text)
    {
        Append(text);
        Append('\n');
    }

    private void EmitLineDirectiveIfNeeded(bool advanceLine)
    {
        if (!emitLineDirectives)
            return;

        if (current is { } wanted)
        {
            if (assumed is not { } currentAssumed ||
                currentAssumed.SourceLine != wanted.SourceLine ||
                !string.Equals(currentAssumed.EscapedSourcePath, wanted.EscapedSourcePath, StringComparison.Ordinal))
            {
                AppendLineDirective(wanted);
            }
            // Keep assumed == wanted for #pragma unroll so no #line directive separates the pragma from the loop header.
            assumed = advanceLine
                ? new CudaMappedLocation(wanted.SourceLine + 1, wanted.EscapedSourcePath)
                : wanted;
        }
        else if (assumed is { } counted)
        {
            assumed = new CudaMappedLocation(counted.SourceLine + 1, counted.EscapedSourcePath);
        }
    }

    private void AppendLineDirective(CudaMappedLocation wanted)
    {
        Append("#line ");
        AppendInt(wanted.SourceLine);
        Append(" \"");
        Append(wanted.EscapedSourcePath);
        Append("\"\n");
    }

    private void PushLoop(string? label)
    {
        if (loopDepth == loops.Length)
            Array.Resize(ref loops, loops.Length * 2);
        loops[loopDepth++] = new LoopEmissionContext(label);
    }

    private void PopLoop() =>
        loops[--loopDepth] = default;

    private bool PopLoopUsed()
    {
        var used = loops[--loopDepth].Used;
        loops[loopDepth] = default;
        return used;
    }

    private void EnsureBufferCapacity(int requiredCapacity)
    {
        if (buffer.Length >= requiredCapacity)
            return;
        var next = ArrayPool<char>.Shared.Rent(requiredCapacity);
        if (length > 0)
            buffer.AsSpan(0, length).CopyTo(next.AsSpan());
        if (buffer.Length > 0)
            ArrayPool<char>.Shared.Return(buffer);
        buffer = next;
    }

    private void Grow(int additional)
    {
        var needed = checked(length + additional);
        var nextSize = buffer.Length <= int.MaxValue / 2
            ? Math.Max(needed, buffer.Length * 2)
            : needed;
        EnsureBufferCapacity(nextSize);
    }

    private void Append(char value)
    {
        if (length == buffer.Length)
            Grow(1);
        buffer[length++] = value;
    }

    private void Append(string value) =>
        Append(value.AsSpan());

    private void Append(ReadOnlySpan<char> value)
    {
        if (value.IsEmpty)
            return;
        if (value.Length > buffer.Length - length)
            Grow(value.Length);
        value.CopyTo(buffer.AsSpan(length));
        length += value.Length;
    }

    private void AppendRepeat(char value, int count)
    {
        if (count <= 0)
            return;
        if (count > buffer.Length - length)
            Grow(count);
        buffer.AsSpan(length, count).Fill(value);
        length += count;
    }

    private void AppendInt(int value)
    {
        if (11 > buffer.Length - length)
            Grow(11);
        if (value.TryFormat(buffer.AsSpan(length), out var written, default, CultureInfo.InvariantCulture))
            length += written;
    }

    private struct LoopEmissionContext(string? label)
    {
        public string? Label { get; } = label;

        public bool Used { get; set; }
    }
}
