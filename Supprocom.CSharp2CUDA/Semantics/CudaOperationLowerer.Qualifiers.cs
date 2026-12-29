using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaOperationLowerer
{
    private const string InvalidUnrollPlacementMessage =
        "Cuda.Unroll must stand directly before a loop, once";
    private const string InvalidUnrollCountMessage =
        "Cuda.Unroll takes no argument or a constant of 1 or more";
    private const string InvalidAnyOrderMessage =
        "Cuda.AnyOrder works only in a method with [TranspileToCUDA]";

    private readonly record struct PendingUnroll(CudaUnrollPragma? Pragma, Location Location);

    private bool? hasConstantMemoryVariables;

    private CudaFunctionBodyIr LowerAsmBody(CudaAsmPlan asm)
    {
        var location = function.Syntax.Identifier.GetLocation();
        var hasOutputs = false;
        var hasInputs = false;
        foreach (var operand in asm.Operands)
        {
            if (operand.IsOutput)
                hasOutputs = true;
            else
                hasInputs = true;
        }
        var hasClobbers = !asm.Clobbers.IsEmpty;

        var builder = new StringBuilder();
        builder.Append(asm.Volatile ? "asm volatile(" : "asm(")
            .Append(QuoteCppString(asm.Template));
        if (hasClobbers)
        {
            AppendAsmOperands(builder, asm.Operands, isOutput: true);
            AppendAsmOperands(builder, asm.Operands, isOutput: false);
            AppendAsmClobbers(builder, asm.Clobbers);
        }
        else if (hasInputs)
        {
            AppendAsmOperands(builder, asm.Operands, isOutput: true);
            AppendAsmOperands(builder, asm.Operands, isOutput: false);
        }
        else if (hasOutputs)
        {
            AppendAsmOperands(builder, asm.Operands, isOutput: true);
        }
        builder.Append(')');

        var statement = new CudaExpressionStatementIr(
            ValueExpression(new CudaValueIr(builder.ToString(), null, CudaEffectIr.Call, false, location)),
            location);
        return new CudaFunctionBodyIr(new CudaBlockStatementIr([statement], location));
    }

    private static void AppendAsmOperands(
        StringBuilder builder,
        ImmutableArray<CudaAsmOperandPlan> operands,
        bool isOutput)
    {
        builder.Append(" :");
        var first = true;
        foreach (var operand in operands)
        {
            if (operand.IsOutput != isOutput)
                continue;
            builder.Append(first ? " " : ", ");
            first = false;
            builder.Append(QuoteCppString(operand.Constraint))
                .Append(isOutput ? "(*" : "(")
                .Append(operand.ParameterName)
                .Append(')');
        }
    }

    private static void AppendAsmClobbers(StringBuilder builder, ImmutableArray<string> clobbers)
    {
        builder.Append(" :");
        var first = true;
        foreach (var clobber in clobbers)
        {
            builder.Append(first ? " " : ", ");
            first = false;
            builder.Append(QuoteCppString(clobber));
        }
    }

    private static string QuoteCppString(string value)
    {
        if (value.Length == 0)
            return "\"\"";
        var builder = new StringBuilder(value.Length + 2);
        builder.Append('"');
        foreach (var character in value)
        {
            switch (character)
            {
                case '\\':
                    builder.Append("\\\\");
                    break;
                case '"':
                    builder.Append("\\\"");
                    break;
                case '\n':
                    builder.Append("\\n");
                    break;
                case '\t':
                    builder.Append("\\t");
                    break;
                case '\r':
                    builder.Append("\\r");
                    break;
                case '\0':
                    builder.Append("\\0");
                    break;
                case '\b':
                    builder.Append("\\b");
                    break;
                case '\f':
                    builder.Append("\\f");
                    break;
                case '\v':
                    builder.Append("\\v");
                    break;
                default:
                    builder.Append(character);
                    break;
            }
        }
        builder.Append('"');
        return builder.ToString();
    }

    private ImmutableArray<CudaStatementIr> LowerStatements(SyntaxList<StatementSyntax> statements)
    {
        if (statements.Count == 0)
            return [];
        if (statements.Count == 1)
        {
            if (TryParseUnroll(statements[0], out var singleParsed))
            {
                if (singleParsed.Pragma is not null)
                    ReportInvalidUnroll(singleParsed.Location, InvalidUnrollPlacementMessage);
                return [];
            }
            return [LowerStatement(statements[0])];
        }
        var buffer = new CudaStatementIr[statements.Count];
        var count = 0;
        PendingUnroll? pending = null;
        foreach (var statement in statements)
        {
            if (TryParseUnroll(statement, out var parsed))
            {
                if (pending is not null)
                {
                    ReportInvalidUnroll(statement.GetLocation(), InvalidUnrollPlacementMessage);
                    pending = new PendingUnroll(null, statement.GetLocation());
                }
                else
                {
                    pending = parsed;
                }
                continue;
            }

            if (pending is { } directive)
            {
                pending = null;
                buffer[count++] = LowerStatementAfterPendingUnroll(statement, directive);
                continue;
            }

            buffer[count++] = LowerStatement(statement);
        }
        if (pending is { Pragma: not null } dangling)
            ReportInvalidUnroll(dangling.Location, InvalidUnrollPlacementMessage);
        if (count == 0)
            return [];
        if (count == buffer.Length)
            return ImmutableCollectionsMarshal.AsImmutableArray(buffer);
        return [.. buffer.AsSpan(0, count)];
    }

    private CudaStatementIr LowerStatementAfterPendingUnroll(StatementSyntax statement, PendingUnroll directive)
    {
        if (statement is ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax)
            return LowerStatementWithUnroll(statement, directive.Pragma);
        if (directive.Pragma is not null)
            ReportInvalidUnroll(directive.Location, InvalidUnrollPlacementMessage);
        return LowerStatement(statement);
    }

    private CudaStatementIr LowerStatementWithUnroll(StatementSyntax statement, CudaUnrollPragma? unroll) =>
        statement switch
        {
            ForStatementSyntax loop => LowerFor(loop) with { Unroll = unroll },
            ForEachStatementSyntax loop => LowerForEach(loop) with { Unroll = unroll },
            WhileStatementSyntax loop => new CudaWhileStatementIr(
                LowerCondition(loop, loop.Condition),
                LowerStatement(loop.Statement),
                loop.GetLocation(),
                unroll),
            DoStatementSyntax loop => new CudaDoWhileStatementIr(
                ScopeForContinue(LowerStatement(loop.Statement), loop, loop.Statement),
                LowerCondition(loop, loop.Condition),
                NewDoContinueLabel(),
                loop.GetLocation(),
                unroll),
            _ => LowerStatement(statement)
        };

    private bool TryParseUnroll(StatementSyntax statement, out PendingUnroll parsed)
    {
        parsed = default;
        if (statement is not ExpressionStatementSyntax { Expression: InvocationExpressionSyntax syntax } ||
            !MayBeUnrollInvocation(syntax) ||
            GetOperation(syntax) is not IInvocationOperation invocation ||
            !plan.IsCudaType(invocation.TargetMethod.ContainingType) ||
            !string.Equals(invocation.TargetMethod.Name, nameof(Cuda.Unroll), StringComparison.Ordinal))
        {
            return false;
        }

        if (invocation.Arguments.IsEmpty)
        {
            parsed = new PendingUnroll(new CudaUnrollPragma(null), statement.GetLocation());
            return true;
        }
        if (invocation.Arguments.Length == 1 &&
            syntax.ArgumentList.Arguments.Count == 1 &&
            plan.TryGetCompileTimeInt(syntax.ArgumentList.Arguments[0].Expression, semanticModel, out var count) &&
            count >= 1)
        {
            parsed = new PendingUnroll(new CudaUnrollPragma(count), statement.GetLocation());
            return true;
        }

        ReportInvalidUnroll(statement.GetLocation(), InvalidUnrollCountMessage);
        parsed = new PendingUnroll(null, statement.GetLocation());
        return true;
    }

    private static bool MayBeUnrollInvocation(InvocationExpressionSyntax syntax)
    {
        var expression = syntax.Expression;
        while (expression is ParenthesizedExpressionSyntax parenthesized)
            expression = parenthesized.Expression;
        return expression switch
        {
            IdentifierNameSyntax name =>
                string.Equals(name.Identifier.ValueText, nameof(Cuda.Unroll), StringComparison.Ordinal),
            MemberAccessExpressionSyntax { Name: IdentifierNameSyntax memberName } =>
                string.Equals(memberName.Identifier.ValueText, nameof(Cuda.Unroll), StringComparison.Ordinal),
            _ => false
        };
    }

    private CudaExpressionIr LowerUnrollOrStorage(IInvocationOperation invocation, CudaCallKind kind)
    {
        if (kind == CudaCallKind.Unroll)
            ReportInvalidUnroll(invocation.Syntax.GetLocation(), InvalidUnrollPlacementMessage);
        else
            ReportUnsupported(invocation.Syntax);
        return InvalidExpression(invocation.Syntax.GetLocation());
    }

    private bool IsCudaAnyOrderMethod(IMethodSymbol method) =>
        string.Equals(method.Name, "AnyOrder", StringComparison.Ordinal) &&
        plan.IsCudaType(method.ContainingType);

    private void ReportInvalidUnroll(Location location, string message) =>
        diagnostics.Add(Diagnostic.Create(CudaDiagnostics.InvalidUnroll, location, message));

    private bool HasConstantMemoryVariables()
    {
        if (hasConstantMemoryVariables is { } cached)
            return cached;
        var found = false;
        foreach (var variable in plan.DeviceVariables)
        {
            if (variable.Kind == CudaDeviceVariableKind.ConstantMemory)
            {
                found = true;
                break;
            }
        }
        hasConstantMemoryVariables = found;
        return found;
    }

    private IFieldSymbol? FindConstantMemoryField(IOperation target)
    {
        if (plan.DeviceVariables.IsEmpty || !HasConstantMemoryVariables())
            return null;
        while (true)
        {
            switch (target.Kind)
            {
                case OperationKind.FieldReference:
                    if (TryStepConstantMemoryField((IFieldReferenceOperation)target, out var constantField, out var fieldNext))
                        return constantField;
                    if (fieldNext is null)
                        return null;
                    target = fieldNext;
                    continue;
                case OperationKind.Conditional:
                    return (IConditionalOperation)target is { IsRef: true, WhenFalse: { } whenFalse } conditional
                        ? FindConstantMemoryField(conditional.WhenTrue) ?? FindConstantMemoryField(whenFalse)
                        : null;
                default:
                    if (StepConstantMemoryContainer(target) is { } next)
                    {
                        target = next;
                        continue;
                    }
                    return null;
            }
        }
    }

    private static IOperation? StepConstantMemoryContainer(IOperation target) => target.Kind switch
    {
        OperationKind.Parenthesized => ((IParenthesizedOperation)target).Operand,
        OperationKind.Conversion when ((IConversionOperation)target).Conversion.IsIdentity =>
            ((IConversionOperation)target).Operand,
        OperationKind.ArrayElementReference =>
            ((IArrayElementReferenceOperation)target).ArrayReference is { Type: not IPointerTypeSymbol } arrayRef
                ? arrayRef
                : null,
        OperationKind.ImplicitIndexerReference => ((IImplicitIndexerReferenceOperation)target).Instance,
        OperationKind.InlineArrayAccess => ((IInlineArrayAccessOperation)target).Instance,
        OperationKind.PropertyReference => ((IPropertyReferenceOperation)target).Instance,
        OperationKind.SimpleAssignment when ((ISimpleAssignmentOperation)target).IsRef =>
            ((ISimpleAssignmentOperation)target).Target,
        _ => null
    };

    private bool TryStepConstantMemoryField(
        IFieldReferenceOperation field,
        out IFieldSymbol? constantField,
        out IOperation? next)
    {
        if (field.Field.IsStatic &&
            plan.TryGetDeviceVariable(field.Field, out var variable) &&
            variable.Kind == CudaDeviceVariableKind.ConstantMemory)
        {
            constantField = field.Field;
            next = null;
            return true;
        }
        constantField = null;
        next = field.Instance is { } instance &&
            !CudaStorageAnalysis.IsPointerMember(field) &&
            instance.Type is not IPointerTypeSymbol
            ? instance
            : null;
        return false;
    }
}
