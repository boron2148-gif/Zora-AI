
import numpy as np


class Adam:
    def __init__(
        self,
        learning_rate=0.001,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8
    ):
        if learning_rate <= 0:
            raise ValueError("Invalid learning rate")

        if not 0 <= beta1 < 1:
            raise ValueError("Invalid beta1")

        if not 0 <= beta2 < 1:
            raise ValueError("Invalid beta2")

        if epsilon <= 0:
            raise ValueError("Invalid epsilon")

        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, parameters, gradients):
        if parameters.keys() != gradients.keys():
            raise ValueError("Parameters and gradients must match")

        for name in parameters:
            if parameters[name].shape != gradients[name].shape:
                raise ValueError("Gradient shape mismatch")

            if not np.all(np.isfinite(parameters[name])):
                raise ValueError("Invalid parameter values")

            if not np.all(np.isfinite(gradients[name])):
                raise ValueError("Invalid gradient values")

        self.t += 1

        for name in parameters:
            if name not in self.m:
                self.m[name] = np.zeros_like(parameters[name])
                self.v[name] = np.zeros_like(parameters[name])

            self.m[name] = (
                self.beta1 * self.m[name]
                + (1 - self.beta1) * gradients[name]
            )

            self.v[name] = (
                self.beta2 * self.v[name]
                + (1 - self.beta2) * gradients[name] ** 2
            )

            m_hat = self.m[name] / (1 - self.beta1 ** self.t)
            v_hat = self.v[name] / (1 - self.beta2 ** self.t)

            parameters[name] -= (
                self.learning_rate * m_hat
                / (np.sqrt(v_hat) + self.epsilon)
            )

        return parameters
