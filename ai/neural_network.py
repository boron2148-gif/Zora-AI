
# Zora AI Neural Network
# Creator: Nayan Boro

import math
import random

class NeuralNetwork:

    def __init__(self, input_size, hidden_size, output_size):

        self.weights1 = [
            [random.uniform(-0.5, 0.5)
             for _ in range(hidden_size)]
            for _ in range(input_size)
        ]

        self.weights2 = [
            [random.uniform(-0.5, 0.5)
             for _ in range(output_size)]
            for _ in range(hidden_size)
        ]

    def sigmoid(self, x):
        return 1 / (1 + math.exp(-max(-60, min(60, x))))

    def forward(self, inputs):

        hidden = []

        for column in range(len(self.weights1[0])):
            total = sum(
                inputs[row] * self.weights1[row][column]
                for row in range(len(inputs))
            )
            hidden.append(self.sigmoid(total))

        output = []

        for column in range(len(self.weights2[0])):
            total = sum(
                hidden[row] * self.weights2[row][column]
                for row in range(len(hidden))
            )
            output.append(self.sigmoid(total))

        return output
