
# ZORA AI CONTEXT MANAGER
# Creator: Nayan Boro

class ContextManager:

    def __init__(self, memory, max_context_turns=5):
        if not isinstance(max_context_turns, int) or isinstance(max_context_turns, bool) or max_context_turns <= 0:
            raise ValueError("max_context_turns must be a positive integer")

        if not hasattr(memory, "get_history"):
            raise TypeError("memory must provide get_history()")

        self.memory = memory
        self.max_context_turns = max_context_turns

    def get_recent_history(self):
        history = self.memory.get_history()
        return history[-self.max_context_turns:]

    def build_context(self):
        lines = []

        for turn in self.get_recent_history():
            user_message = turn.get("user", "")
            assistant_message = turn.get("assistant", "")

            if user_message:
                lines.append("User: " + user_message)

            if assistant_message:
                lines.append("Zora: " + assistant_message)

        return "\n".join(lines)

    def add_current_message(self, message):
        if not isinstance(message, str):
            raise TypeError("message must be a string")

        context = self.build_context()

        if not context:
            return "User: " + message

        return context + "\nUser: " + message

    def clear_context(self):
        self.memory.clear()

    def get_context_size(self):
        return len(self.get_recent_history())
