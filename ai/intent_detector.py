
# ZORA AI INTENT DETECTOR
# Creator: Nayan Boro

import re


class IntentDetector:

    INTENTS = {
        "greeting": [
            "hello", "hi", "hey", "namaste", "good morning",
            "good evening"
        ],
        "goodbye": [
            "bye", "goodbye", "see you", "exit"
        ],
        "question": [
            "what", "why", "how", "when", "where", "who",
            "which", "can you", "is it", "are you"
        ],
        "learning": [
            "teach", "learn", "remember", "save",
            "add knowledge"
        ],
        "command": [
            "open", "close", "start", "stop", "run",
            "delete", "clear"
        ]
    }

    def __init__(self):
        self.patterns = {
            intent: [
                re.compile(
                    r"(?<!\w)" + re.escape(keyword) + r"(?!\w)",
                    re.IGNORECASE
                )
                for keyword in keywords
            ]
            for intent, keywords in self.INTENTS.items()
        }

    def detect(self, text):
        if not isinstance(text, str):
            raise TypeError("Text must be a string")

        text = text.strip()

        if not text:
            return "unknown"

        for intent in (
            "goodbye",
            "greeting",
            "learning",
            "command",
            "question"
        ):
            if any(
                pattern.search(text)
                for pattern in self.patterns[intent]
            ):
                return intent

        if text.endswith("?"):
            return "question"

        return "unknown"

    def detect_all(self, text):
        if not isinstance(text, str):
            raise TypeError("Text must be a string")

        text = text.strip()

        if not text:
            return ["unknown"]

        found = [
            intent
            for intent, patterns in self.patterns.items()
            if any(pattern.search(text) for pattern in patterns)
        ]

        if not found and text.endswith("?"):
            found.append("question")

        return found or ["unknown"]
