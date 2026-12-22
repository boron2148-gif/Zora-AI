# ZORA AI LONG-TERM PERSONAL MEMORY
# Creator: Nayan Boro

import json
import re
from pathlib import Path


class PersonalMemory:
    """Stores only personal facts explicitly shared by the user."""

    def __init__(self, file_path):
        self.file_path = Path(file_path)
        self.facts = {}
        self.load()

    @staticmethod
    def _normalize_key(value):
        value = value.casefold().strip()
        value = re.sub(r"[^\\w\\s]", " ", value)
        value = " ".join(value.split())
        if value.startswith("favorite "):
            value = "favourite " + value[len("favorite "):]
        return value

    def load(self):
        if not self.file_path.exists():
            return
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.facts = {
                    self._normalize_key(key): value.strip()
                    for key, value in data.items()
                    if isinstance(key, str)
                    and isinstance(value, str)
                    and key.strip()
                    and value.strip()
                }
        except (OSError, json.JSONDecodeError):
            self.facts = {}

    def save(self):
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.file_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(self.facts, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        temporary.replace(self.file_path)

    def remember_statement(self, message):
        if not isinstance(message, str):
            return None
        match = re.match(
            r"^my\\s+([a-z][a-z0-9 _'-]{0,39}?)\\s+is\\s+(.{1,100}?)[.!?]*$",
            message.strip(),
            flags=re.IGNORECASE
        )
        if not match:
            return None
        key = self._normalize_key(match.group(1))
        value = match.group(2).strip()
        if not key or not value:
            return None
        self.facts[key] = value
        self.save()
        return key, value

    def recall_question(self, question):
        if not isinstance(question, str):
            return None
        cleaned = question.strip().casefold().rstrip("?!., ")
        match = re.match(
            r"^(?:what is|what's|tell me) my (.+?)(?:\\?)?$",
            cleaned
        )
        if not match:
            return None
        key = self._normalize_key(match.group(1))
        value = self.facts.get(key)
        if value is None:
            return None
        return key, value

    def forget(self, key):
        normalized = self._normalize_key(key)
        if normalized not in self.facts:
            return False
        del self.facts[normalized]
        self.save()
        return True

    def get_facts(self):
        return dict(self.facts)
