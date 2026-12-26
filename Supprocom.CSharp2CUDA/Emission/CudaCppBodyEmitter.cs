using System.Collections.Immutable;
using System.Globalization;
using System.Text;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA.Emission;

internal sealed class CudaCppBodyEmitter(
    string newLine,
    CudaSourcePathMapper sourceMapper,
    bool emitLineDirectives)
{
    private readonly StringBuilder output = new();
    private readonly List<CudaSourceMapEntry> sourceMap = [];
    private readonly Stack<LoopEmissionContext> loops = [];
    private int indentation;
    private int generatedLine = 1;
    private int lineStart;
    // The C# line of the statement being written, and the line the preprocessor gives the next generated line.
    private (string Path, int Line)? current;
    private (string Path, int Line)? assumed;
    private readonly List<(string Path, int Line)> unmapped = [];

    public CudaBodyEmission Emit(CudaFunctionBodyIr body)
    {
        EmitStatement(body.Body);
        return new CudaBodyEmission(
            output.ToString().TrimEnd('\r', '\n'),
            sourceMap.ToImmutableArray());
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
                WriteLine(";");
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
                WriteIndentedLine($"goto {branch.Label};");
                break;
            case CudaLabelStatementIr label:
                WriteIndentedLine($"{label.Label}:;");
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

        WriteLine(";");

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
                    .Append(", ")
                    .Append(array.Length.ToString(CultureInfo.InvariantCulture))
                    .Append(", false)");
                break;
            case CudaFixedArrayBindingKind.ReadOnlyView:
                output.Append("csharp2cuda_readonly_array_view<")
                    .Append(array.ElementTypeName)
                    .Append("> ")
                    .Append(array.BindingName)
                    .Append('(')
                    .Append(array.Name)
                    .Append(", ")
                    .Append(array.Length.ToString(CultureInfo.InvariantCulture))
                    .Append(", false)");
                break;
            default:
                throw new InvalidOperationException(
                    $"Unknown fixed-array binding '{array.BindingKind}'.");
        }
        WriteLine(";");
    }

    private void EmitFixedArray(CudaFixedArrayDeclarationStatementIr array)
    {
        WriteIndent();

        if (array.IsConst)
            output.Append("const ");

        output.Append(array.ElementTypeName)
            .Append(' ')
            .Append(array.Name)
            .Append('[')
            .Append(array.Length.ToString(CultureInfo.InvariantCulture))
            .Append(']');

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

        WriteLine(";");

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
                    .Append('[')
                    .Append(storage.Length.ToString(CultureInfo.InvariantCulture))
                    .Append(']');
                break;
            case CudaStorageKind.DynamicSharedBytes:
                output.Append("extern __shared__ __align__(")
                    .Append(storage.Alignment.ToString(CultureInfo.InvariantCulture))
                    .Append(") unsigned char ")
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
        WriteLine(";");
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
            WriteLine(";");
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
                WriteIndentedLine(label is null ? "default:" : $"case {label}:");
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
        WriteLine(";");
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
        WriteLine(";");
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
        var text = pragma.Count is { } count
            ? $"#pragma unroll {count.ToString(CultureInfo.InvariantCulture)}"
            : "#pragma unroll";
        WriteIndent();
        output.Append(text).Append(newLine);
        if (emitLineDirectives && current is { } wanted)
        {
            if (assumed != wanted)
            {
                var directive = "#line " + wanted.Line.ToString(CultureInfo.InvariantCulture) +
                    " \"" + CudaSourcePathMapper.EscapeDirectivePath(wanted.Path) + "\"" + newLine;
                output.Insert(lineStart, directive);
                generatedLine++;
            }
            // Keep assumed == wanted so no #line directive separates the pragma from the loop header.
            assumed = wanted;
        }
        else if (assumed is { } counted)
        {
            assumed = (counted.Path, counted.Line + 1);
        }
        generatedLine++;
        lineStart = output.Length;
    }

    private void WriteIndentedLine(string text)
    {
        WriteIndent();
        WriteLine(text);
    }

    private void WriteIndent() => output.Append(' ', indentation * 4);

    private void EmitLocation(Location location)
    {
        var mapped = sourceMapper.Map(location);
        if (mapped is null)
            return;

        current = (mapped.SourcePath, mapped.SourceLine);
        unmapped.Add((mapped.SourcePath, mapped.SourceLine));
    }

    private void WriteLine(string text = "")
    {
        output.Append(text).Append(newLine);
        if (emitLineDirectives && current is { } wanted)
        {
            if (assumed != wanted)
            {
                var directive = "#line " + wanted.Line.ToString(CultureInfo.InvariantCulture) +
                    " \"" + CudaSourcePathMapper.EscapeDirectivePath(wanted.Path) + "\"" + newLine;
                output.Insert(lineStart, directive);
                generatedLine++;
            }
            assumed = (wanted.Path, wanted.Line + 1);
        }
        else if (assumed is { } counted)
        {
            assumed = (counted.Path, counted.Line + 1);
        }

        foreach (var (path, line) in unmapped)
            sourceMap.Add(new CudaSourceMapEntry(path, line, generatedLine));
        unmapped.Clear();
        generatedLine++;
        lineStart = output.Length;
    }

    private sealed class LoopEmissionContext(string? label)
    {
        public string? Label { get; } = label;

        public bool Used { get; set; }
    }
}
