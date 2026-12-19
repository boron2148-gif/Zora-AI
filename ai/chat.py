
# ZORA AI CHAT ENGINE
# Creator: Nayan Boro

from ai.dataset import load_data

class ZoraAI:

    def __init__(self):
        self.name = "Zora AI"
        self.creator = "Nayan Boro"
        self.data = load_data()

    def reply(self, question):

        question = question.lower().strip()

        for item in self.data:
            if item["question"].lower() in question:
                return item["answer"]

        return "I am still learning. Please teach me!"

if __name__ == "__main__":

    ai = ZoraAI()

    print("Welcome to Zora AI!")
    print("Created by Nayan Boro")

    while True:
        question = input("You: ")

        if question.lower() == "exit":
            break

        print("Zora:", ai.reply(question))
