
import numpy as np

from ai.model_loader import ModelLoader


class TextGenerator:

    def __init__(self, loader=None, max_new_tokens=50):

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        self.loader = loader or ModelLoader()

        self.model = None
        self.tokenizer = None
        self.max_new_tokens = max_new_tokens

    def load(self):

        self.model, self.tokenizer = self.loader.load()

        self.model.eval()

        return self

    def generate(self, prompt):

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Load the model before generating")

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        bos_id = self.tokenizer.vocabulary[
            self.tokenizer.BOS
        ]

        eos_id = self.tokenizer.vocabulary[
            self.tokenizer.EOS
        ]

        prompt_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=True
        )

        if len(prompt_ids) >= self.model.max_length:
            raise ValueError("Prompt is too long")

        generated = [bos_id]

        # The source encoder does not change while generating a response.
        # Computing it once avoids repeating the most expensive source pass
        # for every output token on low-power devices.
        source_ids = np.asarray(prompt_ids, dtype=np.int64)
        encoder_memory = self.model.encode_source(source_ids)

        for _ in range(self.max_new_tokens):

            decoder_ids = np.asarray(
                generated,
                dtype=np.int64
            )

            logits = self.model.forward(
                source_ids,
                decoder_ids,
                encoder_memory=encoder_memory
            )

            next_token_logits = logits[-1].copy()

            # Prevent generating padding and BOS
            next_token_logits[
                self.tokenizer.vocabulary[self.tokenizer.PAD]
            ] = -np.inf

            next_token_logits[bos_id] = -np.inf

            if not np.all(np.isfinite(
                next_token_logits[
                    np.isfinite(next_token_logits)
                ]
            )):
                raise FloatingPointError(
                    "Invalid generation logits"
                )

            next_token = int(
                np.argmax(next_token_logits)
            )

            if next_token == eos_id:
                break

            generated.append(next_token)

            if len(generated) >= self.model.max_length:
                break

        return self.tokenizer.decode(generated[1:])


def main():

    generator = TextGenerator()

    generator.load()

    print("\nZora AI is ready!")
    print("Type 'exit' to stop.\n")

    while True:

        prompt = input("You: ").strip()

        if prompt.lower() == "exit":
            print("Zora AI: Goodbye!")
            break

        if not prompt:
            continue

        try:
            response = generator.generate(prompt)
            print("Zora AI:", response)

        except Exception as error:
            print("Generation error:", error)


if __name__ == "__main__":
    main()
