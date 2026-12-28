using System.Globalization;
using System.Text;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA.Emission;

internal sealed class CudaCppBodyEmitter(
    CudaSourcePathMapper sourceMapper,
    bool emitLineDirectives)
{
    private const int CachedIndentLevels = 32;
    private static readonly string IndentSpaces = new(' ', CachedIndentLevels * 4);
    private readonly StringBuilder output = new(256);
    private readonly Stack<LoopEmissionContext> loops = [];
    private int indentation;
    // The C# line of the statement being written, and the line the preprocessor gives the next generated line.
    private CudaMappedLocation? current;
    private CudaMappedLocation? assumed;

    public CudaBodyEmission Emit(CudaFunctionBodyIr body)
    {
        var estimatedCapacity = Math.Min(body.Body.Statements.Length, 4096) * (emitLineDirectives ? 96 : 64);
        if (estimatedCapacity > 256)
            output.EnsureCapacity(estimatedCapacity);
        EmitStatement(body.Body);
        var length = output.Length;
        while (length > 0 && output[length - 1] is '\r' or '\n')
            length--;
        return new CudaBodyEmission(output.ToString(0, length));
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
                output.Append(expression.Expression.Value.Code);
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
                output.Append("goto ").Append(branch.Label);
                WriteLine(';');
                break;
            case CudaLabelStatementIr label:
                WriteIndent();
                output.Append(label.Label);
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
            output.Append("const ");

        output.Append(declaration.TypeName)
            .Append(' ')
            .Append(declaration.Name);

        if (declaration.Initializer is not null)
            output.Append(" = ").Append(declaration.Initializer.Code);

        WriteLine(';');
    }

    private void EmitArrayBinding(CudaFixedArrayDeclarationStatementIr array)
    {
        WriteIndent();
        switch (array.BindingKind)
        {
            case CudaFixedArrayBindingKind.Pointer:
                output.Append(array.ElementTypeName)
                    .Append("* ")
                    .Append(array.BindingName)
                    .Append(" = ")
                    .Append(array.Name);
                break;
            case CudaFixedArrayBindingKind.WritableView:
                output.Append("csharp2cuda_array_view<")
                    .Append(array.ElementTypeName)
                    .Append("> ")
                    .Append(array.BindingName)
                    .Append('(')
                    .Append(array.Name)
                    .Append(", ");
                AppendInt(output, array.Length);
                output.Append(", false)");
                break;
            case CudaFixedArrayBindingKind.ReadOnlyView:
                output.Append("csharp2cuda_readonly_array_view<")
                    .Append(array.ElementTypeName)
                    .Append("> ")
                    .Append(array.BindingName)
                    .Append('(')
                    .Append(array.Name)
                    .Append(", ");
                AppendInt(output, array.Length);
                output.Append(", false)");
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
            output.Append("const ");

        output.Append(array.ElementTypeName)
            .Append(' ')
            .Append(array.Name)
            .Append('[');
        AppendInt(output, array.Length);
        output.Append(']');

        if (!array.Initializers.IsEmpty)
        {
            output.Append(" = { ");
            for (var index = 0; index < array.Initializers.Length; index++)
            {
                if (index > 0)
                    output.Append(", ");
                output.Append(array.Initializers[index].Code);
            }
            output.Append(" }");
        }
        else if (array.ZeroInitialize)
        {
            output.Append(" = {}");
        }

        WriteLine(';');

        if (array.BindingName is not null)
            EmitArrayBinding(array);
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
                output.Append("__shared__ ")
                    .Append(storage.ElementTypeName)
                    .Append(' ')
                    .Append(storage.Name);
                break;
            case CudaStorageKind.SharedArray:
                output.Append("__shared__ ")
                    .Append(storage.ElementTypeName)
                    .Append(' ')
                    .Append(storage.Name)
                    .Append('[');
                AppendInt(output, storage.Length);
                output.Append(']');
                break;
            case CudaStorageKind.DynamicSharedBytes:
                output.Append("extern __shared__ __align__(");
                AppendInt(output, storage.Alignment);
                output.Append(") unsigned char ")
                    .Append(storage.Name)
                    .Append("[]");
                break;
            case CudaStorageKind.DynamicSharedArray:
                output.Append("extern __shared__ ")
                    .Append(storage.ElementTypeName)
                    .Append(' ')
                    .Append(storage.Name)
                    .Append("[]");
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
        output.Append("if (").Append(conditional.Condition.Value.Code).Append(')');
        WriteLine();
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
        output.Append("if (!(").Append(loop.Condition.Value.Code).Append("))");
        WriteLine();
        indentation++;
        WriteIndentedLine("break;");
        indentation--;
        loops.Push(new LoopEmissionContext(null));
        EmitStatement(loop.Body);
        loops.Pop();
        indentation--;
        WriteIndentedLine("}");
    }

    private void EmitDoWhile(CudaDoWhileStatementIr loop)
    {
        EmitUnroll(loop.Unroll);
        WriteIndentedLine("while (true)");
        WriteIndentedLine("{");
        indentation++;
        var context = new LoopEmissionContext(loop.ContinueLabel);
        loops.Push(context);
        EmitStatement(loop.Body);
        loops.Pop();
        if (context.Used)
        {
            WriteIndent();
            output.Append(loop.ContinueLabel).Append(':');
            WriteLine();
        }
        EmitPrefix(loop.Condition);
        WriteIndent();
        output.Append("if (!(").Append(loop.Condition.Value.Code).Append("))");
        WriteLine();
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
            output.Append("if (!(").Append(loop.Condition.Value.Code).Append("))");
            WriteLine();
            indentation++;
            WriteIndentedLine("break;");
            indentation--;
        }

        var context = new LoopEmissionContext(loop.ContinueLabel);
        loops.Push(context);
        EmitStatement(loop.Body);
        loops.Pop();
        if (context.Used)
        {
            WriteIndent();
            output.Append(loop.ContinueLabel).Append(':');
            WriteLine();
        }
        foreach (var incrementor in loop.Incrementors)
        {
            EmitPrefix(incrementor);
            WriteIndent();
            output.Append(incrementor.Value.Code);
            WriteLine(';');
        }
        if (context.Used && loop.Incrementors.IsEmpty)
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
        output.Append("switch (").Append(selection.Value.Value.Code).Append(')');
        WriteLine();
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
                output.Append("case ").Append(label);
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
        output.Append("return ").Append(returned.Expression.Value.Code);
        WriteLine(';');
    }

    private void EmitContinue()
    {
        var context = loops.Peek();
        if (context.Label is null)
        {
            WriteIndentedLine("continue;");
            return;
        }
        context.Used = true;
        WriteIndent();
        output.Append("goto ").Append(context.Label);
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
        output.Append("#pragma unroll");
        if (pragma.Count is { } count)
        {
            output.Append(' ');
            AppendInt(output, count);
        }
        output.Append('\n');
    }

    private void WriteIndentedLine(string text)
    {
        WriteIndent();
        output.Append(text).Append('\n');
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
            output.Append(IndentSpaces.AsSpan(0, count));
        else
            output.Append(' ', count);
    }

    private void EmitLocation(Location location)
    {
        if (!emitLineDirectives)
            return;
        if (sourceMapper.Map(location) is not { } mapped)
            return;

        current = mapped;
    }

    private void WriteLine() =>
        output.Append('\n');

    private void WriteLine(char character) =>
        output.Append(character).Append('\n');

    private void WriteLine(string text) =>
        output.Append(text).Append('\n');

    private void EmitLineDirectiveIfNeeded(bool advanceLine)
    {
        if (!emitLineDirectives)
            return;

        if (current is { } wanted)
        {
            if (assumed != wanted)
                AppendLineDirective(wanted);
            // Keep assumed == wanted for #pragma unroll so no #line directive separates the pragma from the loop header.
            assumed = advanceLine
                ? wanted with { SourceLine = wanted.SourceLine + 1 }
                : wanted;
        }
        else if (assumed is { } counted)
        {
            assumed = counted with { SourceLine = counted.SourceLine + 1 };
        }
    }

    private void AppendLineDirective(CudaMappedLocation wanted)
    {
        output.Append("#line ");
        AppendInt(output, wanted.SourceLine);
        output.Append(" \"")
            .Append(wanted.EscapedSourcePath)
            .Append("\"\n");
    }

    private static void AppendInt(StringBuilder target, int value)
    {
        Span<char> buffer = stackalloc char[11];
        if (value.TryFormat(buffer, out var written, default, CultureInfo.InvariantCulture))
            target.Append(buffer[..written]);
    }

    private sealed class LoopEmissionContext(string? label)
    {
        public string? Label { get; } = label;

        public bool Used { get; set; }
    }
}
