
class LearningRateScheduler:

    def __init__(
        self,
        initial_lr=0.001,
        decay_rate=0.95,
        decay_steps=100
    ):

        if initial_lr <= 0:
            raise ValueError("Initial learning rate must be positive")

        if not 0 < decay_rate <= 1:
            raise ValueError("Decay rate must be between 0 and 1")

        if decay_steps <= 0:
            raise ValueError("Decay steps must be positive")

        self.initial_lr = initial_lr
        self.decay_rate = decay_rate
        self.decay_steps = decay_steps

    def get_lr(self, step):

        if step < 0:
            raise ValueError("Step cannot be negative")

        return self.initial_lr * (
            self.decay_rate ** (step // self.decay_steps)
        )
