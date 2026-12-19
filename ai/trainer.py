
# Zora AI Training Engine
# Creator: Nayan Boro

class Trainer:

    def __init__(self, model, learning_rate=0.01):
        self.model = model
        self.learning_rate = learning_rate

    def train_step(self, inputs, targets):
        predictions = self.model.forward(inputs)

        loss = 0.0

        for prediction, target in zip(predictions, targets):
            loss += (prediction - target) ** 2

        loss /= len(targets)

        return loss

    def train(self, dataset, epochs=10):

        for epoch in range(epochs):
            total_loss = 0.0

            for inputs, targets in dataset:
                loss = self.train_step(inputs, targets)
                total_loss += loss

            print(
                "Epoch:",
                epoch + 1,
                "Loss:",
                total_loss / max(1, len(dataset))
            )
