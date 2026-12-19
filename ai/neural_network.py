
# Zora AI Neural Network
# Creator: Nayan Boro

import math
import random


class NeuralNetwork:

    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate

        # Input to hidden weights
        self.weights1 = [
            [random.uniform(-0.5, 0.5) for _ in range(input_size)]
            for _ in range(hidden_size)
        ]

        # Hidden to output weights
        self.weights2 = [
            [random.uniform(-0.5, 0.5) for _ in range(hidden_size)]
            for _ in range(output_size)
        ]

        # Biases
        self.bias1 = [0.0 for _ in range(hidden_size)]
        self.bias2 = [0.0 for _ in range(output_size)]

    def sigmoid(self, x):
        x = max(-60, min(60, x))
        return 1 / (1 + math.exp(-x))

    def sigmoid_derivative(self, output):
        return output * (1 - output)

    def forward(self, inputs):

        if len(inputs) != self.input_size:
            raise ValueError("Input size does not match")

        self.inputs = inputs

        # Hidden layer
        self.hidden = []

        for i in range(self.hidden_size):
            total = self.bias1[i]

            for j in range(self.input_size):
                total += inputs[j] * self.weights1[i][j]

            self.hidden.append(self.sigmoid(total))

        # Output layer
        self.output = []

        for i in range(self.output_size):
            total = self.bias2[i]

            for j in range(self.hidden_size):
                total += self.hidden[j] * self.weights2[i][j]

            self.output.append(self.sigmoid(total))

        return self.output

    def train(self, inputs, targets):

        if len(targets) != self.output_size:
            raise ValueError("Target size does not match")

        # Forward pass
        outputs = self.forward(inputs)

        # Output layer error
        output_errors = []

        for i in range(self.output_size):
            error = targets[i] - outputs[i]
            output_errors.append(
                error * self.sigmoid_derivative(outputs[i])
            )

        # Hidden layer error
        hidden_errors = []

        for i in range(self.hidden_size):
            error = 0

            for j in range(self.output_size):
                error += output_errors[j] * self.weights2[j][i]

            hidden_errors.append(
                error * self.sigmoid_derivative(self.hidden[i])
            )

        # Update output weights and biases
        for i in range(self.output_size):
            for j in range(self.hidden_size):
                self.weights2[i][j] += (
                    self.learning_rate
                    * output_errors[i]
                    * self.hidden[j]
                )

            self.bias2[i] += self.learning_rate * output_errors[i]

        # Update hidden weights and biases
        for i in range(self.hidden_size):
            for j in range(self.input_size):
                self.weights1[i][j] += (
                    self.learning_rate
                    * hidden_errors[i]
                    * inputs[j]
                )

            self.bias1[i] += self.learning_rate * hidden_errors[i]

        # Mean squared error
        loss = sum(
            (targets[i] - outputs[i]) ** 2
            for i in range(self.output_size)
        ) / self.output_size

        return loss

    def predict(self, inputs):
        return self.forward(inputs)

    def fit(self, training_data, epochs=1000):

        for epoch in range(epochs):
            total_loss = 0

            for inputs, targets in training_data:
                total_loss += self.train(inputs, targets)

            average_loss = total_loss / len(training_data)

            if (epoch + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}, "
                    f"Loss: {average_loss:.6f}"
                )
