
class SGD:
    def __init__(self, learning_rate=0.01):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive")

        self.learning_rate = learning_rate

    def step(self, parameters, gradients):
        if parameters.keys() != gradients.keys():
            raise ValueError("Parameters and gradients must match")

        for name in parameters:
            if parameters[name].shape != gradients[name].shape:
                raise ValueError("Gradient shape mismatch")

            parameters[name] -= (
                self.learning_rate * gradients[name]
            )

        return parameters
