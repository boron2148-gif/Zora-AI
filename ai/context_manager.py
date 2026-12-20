
# ZORA AI CONTEXT MANAGER
# Creator: Nayan Boro

class ContextManager:

    def __init__(
        self,
        memory,
        max_context_turns=5,
        max_context_chars=12000
    ):
        if (
            not isinstance(max_context_turns, int)
            or isinstance(max_context_turns, bool)
            or max_context_turns <= 0
        ):
            raise ValueError(
                "max_context_turns must be a positive integer"
            )

        if (
            not isinstance(max_context_chars, int)
            or isinstance(max_context_chars, bool)
            or max_context_chars <= 0
        ):
            raise ValueError(
                "max_context_chars must be a positive integer"
            )

        if not hasattr(memory, "get_history"):
            raise TypeError(
                "memory must provide get_history()"
            )

        if not callable(getattr(memory, "clear", None)):
            raise TypeError(
                "memory must provide clear()"
            )

        self.memory = memory
        self.max_context_turns = max_context_turns
        self.max_context_chars = max_context_chars

    def get_recent_history(self):
        history = self.memory.get_history()

        if not isinstance(history, list):
            return []

        valid_history = [
            turn for turn in history
            if isinstance(turn, dict)
        ]

        return valid_history[-self.max_context_turns:]

    def build_context(self):
        lines = []

        for turn in self.get_recent_history():
            user_message = turn.get("user", "")
            assistant_message = turn.get("assistant", "")

            if isinstance(user_message, str) and user_message:
                lines.append("User: " + user_message)

            if isinstance(assistant_message, str) and assistant_message:
                lines.append("Zora: " + assistant_message)

        context = "\n".join(lines)

        if len(context) <= self.max_context_chars:
            return context

        # Keep the newest conversation content
        context = context[-self.max_context_chars:]

        # Avoid starting in the middle of a conversation line
        newline_position = context.find("\n")

        if newline_position != -1:
            context = context[newline_position + 1:]

        return context

    def add_current_message(self, message):
        if not isinstance(message, str):
            raise TypeError("message must be a string")

        message = message.strip()

        if not message:
            raise ValueError("message cannot be empty")

        context = self.build_context()

        current_message = "User: " + message

        if not context:
            return current_message

        return context + "\n" + current_message

    def clear_context(self):
        self.memory.clear()

    def get_context_size(self):
        return len(self.get_recent_history())

    def get_context_char_count(self):
        return len(self.build_context())


if __name__ == "__main__":
    print("Zora AI Context Manager loaded successfully!")
    
