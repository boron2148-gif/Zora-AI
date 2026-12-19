
# Zora AI Training Engine
# Creator: Nayan Boro

class Trainer:

    def __init__(self, model):
        self.model = model
        self.history = []

    def train_step(self, inputs, targets):

        # Neural network performs forward pass,
        # backpropagation and weight updates.
        loss = self.model.train(inputs, targets)

        return loss

    def train(self, dataset, epochs=10):

        if epochs <= 0:
            raise ValueError("Epochs must be greater than zero")

        if not dataset:
            raise ValueError("Training dataset is empty")

        self.history = []

        for epoch in range(epochs):

            total_loss = 0.0

            for inputs, targets in dataset:
                loss = self.train_step(inputs, targets)
                total_loss += loss

            average_loss = total_loss / len(dataset)
            self.history.append(average_loss)

            print(
                f"Epoch: {epoch + 1}/{epochs} "
                f"Loss: {average_loss:.6f}"
            )

        return self.history
        
