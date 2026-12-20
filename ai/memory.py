
# ZORA AI CONVERSATION MEMORY
# Creator: Nayan Boro

class ConversationMemory:

    def __init__(self, max_turns=10):
        if not isinstance(max_turns, int) or max_turns <= 0:
            raise ValueError("max_turns must be a positive integer")

        self.max_turns = max_turns
        self.history = []

    def add_turn(self, user_message, assistant_message):
        if not isinstance(user_message, str):
            raise TypeError("user_message must be a string")

        if not isinstance(assistant_message, str):
            raise TypeError("assistant_message must be a string")

        if not user_message.strip() or not assistant_message.strip():
            return

        self.history.append({
            "user": user_message.strip(),
            "assistant": assistant_message.strip()
        })

        self.history = self.history[-self.max_turns:]

    def get_history(self):
        return [turn.copy() for turn in self.history]

    def get_context(self):
        context = []

        for turn in self.history:
            context.append("User: " + turn["user"])
            context.append("Zora: " + turn["assistant"])

        return "\n".join(context)

    def clear(self):
        self.history.clear()

    def __len__(self):
        return len(self.history)
