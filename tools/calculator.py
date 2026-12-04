
import ast
import operator
import math


# Supported mathematical operations
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression):
    """
    Safely evaluates basic mathematical expressions.

    Supports:
    Addition, subtraction, multiplication,
    division, powers, modulo, and parentheses.
    """

    try:
        tree = ast.parse(expression, mode="eval")

        def evaluate(node):

            if isinstance(node, ast.Expression):
                return evaluate(node.body)

            elif isinstance(node, ast.Constant):
                if isinstance(node.value, (int, float)):
                    return node.value

                raise ValueError("Only numbers are allowed.")

            elif isinstance(node, ast.BinOp):
                operation = OPERATORS.get(type(node.op))

                if operation is None:
                    raise ValueError("Unsupported operation.")

                left = evaluate(node.left)
                right = evaluate(node.right)

                if isinstance(node.op, ast.Pow) and abs(right) > 100:
                    raise ValueError("Exponent is too large.")

                result = operation(left, right)

                if isinstance(result, (int, float)) and not math.isfinite(result):
                    raise ValueError("Result is not finite.")

                return result

            elif isinstance(node, ast.UnaryOp):
                operation = OPERATORS.get(type(node.op))

                if operation is None:
                    raise ValueError("Unsupported operation.")

                return operation(evaluate(node.operand))

            else:
                raise ValueError("Invalid mathematical expression.")

        result = evaluate(tree)

        return {
            "success": True,
            "result": result
        }

    except (ValueError, TypeError, ZeroDivisionError, OverflowError, SyntaxError) as error:
        return {
            "success": False,
            "error": str(error)
        }
