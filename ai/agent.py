"""Safe tool router for Zora AI."""
import ast
import operator
import re

from ai.web_search import WebSearchAgent


class AgentEngine:
    """Routes supported requests to safe built-in tools."""

    def __init__(self, web_searcher=None):
        self.web_searcher = web_searcher or WebSearchAgent()
        self.tools = {
            "calculator": self._calculate,
            "task_planner": self._make_plan,
            "web_search": self.web_searcher.search,
            "web_explain": self.web_searcher.explain,
        }

    @staticmethod
    def _eval_math(node):
        operations = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
            ast.Pow: operator.pow,
        }
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = AgentEngine._eval_math(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            left = AgentEngine._eval_math(node.left)
            right = AgentEngine._eval_math(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 8:
                raise ValueError("Exponent is too large.")
            result = operations[type(node.op)](left, right)
            if abs(result) > 1e15:
                raise ValueError("Result is too large.")
            return result
        raise ValueError("Only basic arithmetic is supported.")

    def _calculate(self, expression):
        expression = expression.strip().replace(",", "")
        if not expression or len(expression) > 100:
            return None
        if not re.fullmatch(r"[0-9\s()+\-*/%.]+", expression):
            return None
        try:
            tree = ast.parse(expression, mode="eval")
            result = self._eval_math(tree.body)
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            return "The answer is " + str(result) + "."
        except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError):
            return "I couldn't calculate that expression. Please check the maths."

    @staticmethod
    def _make_plan(task):
        task = re.sub(r"\s+", " ", task).strip(" .!?")
        if not task:
            return "Tell me what you want to plan."
        if len(task) > 180:
            task = task[:177].rstrip() + "..."
        return (
            "Here is a simple plan for: " + task + "\n"
            "1. Define the goal and what success looks like.\n"
            "2. Break the work into small, manageable steps.\n"
            "3. Complete the most important step first.\n"
            "4. Check your progress and adjust the next steps.\n"
            "5. Review the result and note what is still needed."
        )

    def run(self, message):
        """Return a tool response, or None when no supported tool applies."""
        if not isinstance(message, str):
            return None
        text = message.strip()
        if not text:
            return None

        # Accept common Unicode arithmetic symbols used in chat keyboards.
        text = text.translate(str.maketrans({"×": "*", "÷": "/", "−": "-", "–": "-"}))

        explain_match = re.match(
            r"^(?:explain|summarize|summarise)\s+(.+)$",
            text, re.IGNORECASE
        )
        if explain_match:
            topic = explain_match.group(1).strip().rstrip(" .!?")
            # Use live search only when the user explicitly asks about
            # recent/current information. General explanations should use
            # Zora's local knowledge and training data first.
            if topic and re.search(
                r"\\b(latest|recent|current|today|tonight|news|this week|this month)\\b",
                topic,
                re.IGNORECASE,
            ):
                return self.tools["web_explain"](topic)

        search_patterns = (
            r"^(?:search for|search|look up|research)\s+(.+)$",
            r"^(?:find information about|find out about|tell me the latest about)\s+(.+)$",
        )
        for pattern in search_patterns:
            search_match = re.match(pattern, text, re.IGNORECASE)
            if search_match:
                return self.tools["web_search"](search_match.group(1))

        calc_match = re.match(
            r"^(?:calculate|compute|solve)\s+(.+)$", text, re.IGNORECASE
        )
        if not calc_match:
            calc_match = re.match(
                r"^(?:what is|what's)\s+([0-9\s()+\-*/%.]+)\??$",
                text, re.IGNORECASE
            )
        if calc_match:
            return self.tools["calculator"](calc_match.group(1).rstrip("?"))

        plan_match = re.match(
            r"^(?:make|create|build)\s+(?:a\s+)?plan\s+"
            r"(?:for|to)\s+(.+)$",
            text, re.IGNORECASE
        )
        if not plan_match:
            plan_match = re.match(
                r"^plan\s+(?:for|to)\s+(.+)$", text, re.IGNORECASE
            )
        if plan_match:
            return self.tools["task_planner"](plan_match.group(1))

        return None
