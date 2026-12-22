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

# Create one chatbot instance.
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
        language = detect_language(message.strip(), requested_language)
        ai.set_language(language)
        answer = ai.reply(message.strip())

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
