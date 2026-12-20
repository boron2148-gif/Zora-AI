
# ZORA AI PERSISTENT MEMORY
# Creator: Nayan Boro

import json
from pathlib import Path


class PersistentMemory:

    def __init__(self, file_path="data/chat_memory.json", max_turns=100):
        if not isinstance(max_turns, int) or isinstance(max_turns, bool) or max_turns <= 0:
            raise ValueError("max_turns must be a positive integer")

        self.file_path = Path(file_path)
        self.max_turns = max_turns
        self.history = []

        self.load()

    def load(self):
        if not self.file_path.exists():
            return

        try:
            with self.file_path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, list):
                self.history = [
                    item for item in data
                    if isinstance(item, dict)
                    and isinstance(item.get("user"), str)
                    and isinstance(item.get("assistant"), str)
                ][-self.max_turns:]

        except (OSError, json.JSONDecodeError):
            self.history = []

    def save(self):
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_file = self.file_path.with_suffix(".tmp")

        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(
                self.history,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary_file.replace(self.file_path)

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
        self.save()

    def get_history(self):
        return [item.copy() for item in self.history]

    def get_context(self):
        context = []

        for item in self.history:
            context.append("User: " + item["user"])
            context.append("Zora: " + item["assistant"])

        return "\n".join(context)

    def clear(self):
        self.history.clear()
        self.save()

    def __len__(self):
        return len(self.history)
        
