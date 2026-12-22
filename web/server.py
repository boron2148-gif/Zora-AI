from pathlib import Path

from flask import Flask, jsonify, request, send_file

from ai.chat import ZoraAI
from ai.generate import TextGenerator

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

# Load the trained model when available.
generator = None

try:
    generator = TextGenerator().load()
    print("Zora AI transformer loaded!")
except Exception as error:
    print("Transformer unavailable:", error)

# Create one chatbot instance so learned answers remain available
# while this server process is running and are saved to disk.
ai = ZoraAI()


def detect_language(message, requested_language="Auto"):
    """Choose a language from the selector or detect Devanagari Hindi."""
    requested = requested_language.strip().title() if isinstance(
        requested_language, str
    ) else "Auto"

    if requested != "Auto":
        return requested

    if any("\u0900" <= character <= "\u097f" for character in message):
        return "Hindi"

    return "English"


if generator is not None:
    ai.set_generator(generator)


@app.route("/", methods=["GET"])
def home():
    return send_file(BASE_DIR / "web" / "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "name": "Zora AI",
        "model_loaded": generator is not None
    })


@app.route("/api/history", methods=["GET"])
def history():
    """Return recent conversation turns for the website."""
    return jsonify({
        "history": ai.get_memory(),
        "context": ai.get_context(),
        "count": ai.get_context_size()
    })


@app.route("/api/memory/clear", methods=["POST"])
def clear_memory():
    """Clear conversation history without deleting learned answers."""
    try:
        ai.clear_memory()
        return jsonify({
            "status": "cleared",
            "reply": "Conversation memory cleared. Learned answers are still saved."
        })
    except Exception:
        app.logger.exception("Clearing conversation memory failed")
        return jsonify({"error": "Zora AI could not clear conversation memory."}), 500


@app.route("/api/teach", methods=["POST"])
def teach():
    """Save a question and answer supplied by the user."""
    data = request.get_json(silent=True) or {}
    question = data.get("question", "")
    answer = data.get("answer", "")

    if not isinstance(question, str) or not isinstance(answer, str):
        return jsonify({
            "error": "Question and answer must be text."
        }), 400

    try:
        ai.learn(question, answer)
        return jsonify({
            "status": "learned",
            "reply": "Learned successfully! You can ask me that question now."
        })
    except (TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Teaching request failed")
        return jsonify({"error": "Zora AI could not save that answer."}), 500


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}

    message = data.get("message", "")
    requested_language = data.get("language", "Auto")

    if not isinstance(message, str) or not message.strip():
        return jsonify({
            "error": "Please enter a message."
        }), 400

    try:
        message = message.strip()

        # Website memory commands. Accept common spelling variations.
        command = message.casefold().strip().rstrip("?!.,")
        history_commands = {"history", "histry", "histroy", "histori"}

        if command in history_commands:
            context = ai.get_context()
            return jsonify({
                "reply": context or "No conversation history yet.",
                "language": "English"
            })

        if message.casefold() == "clear":
            ai.clear_memory()
            return jsonify({
                "reply": "Conversation memory cleared. Learned answers are still saved.",
                "language": "English"
            })

        # Website teaching syntax:
        # teach: question => answer
        if message.casefold().startswith("teach:"):
            instruction = message[6:].strip()
            if "=>" not in instruction:
                return jsonify({
                    "error": "Use this format: teach: question => answer"
                }), 400

            question, answer = instruction.split("=>", 1)
            ai.learn(question.strip(), answer.strip())

            return jsonify({
                "reply": "Learned successfully! Ask me the same question to test it.",
                "language": "English"
            })

        language = detect_language(message, requested_language)
        ai.set_language(language)
        answer = ai.reply(message)

        return jsonify({
            "reply": answer,
            "language": ai.current_language
        })

    except (ValueError, TypeError) as error:
        return jsonify({
            "error": str(error)
        }), 400

    except Exception:
        app.logger.exception("Chat request failed")

        return jsonify({
            "error": "Zora AI could not process your message."
        }), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=8000,
        debug=False
    )
