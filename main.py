
# Zora AI - Main Application
# Creator: Nayan Boro

from ai.chat import ZoraAI

def main():
    ai = ZoraAI()

    print("=" * 35)
    print("Welcome to Zora AI")
    print("Created by Nayan Boro")
    print("Type exit to close")
    print("=" * 35)

    while True:
        question = input("You: ")

        if question.lower().strip() == "exit":
            print("Zora AI: Goodbye!")
            break

        answer = ai.reply(question)
        print("Zora AI:", answer)


if __name__ == "__main__":
    main()
