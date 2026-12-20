
import numpy as np

from ai.adam import Adam
from ai.loss import CrossEntropyLoss


class Trainer:

    def __init__(
        self,
        model,
        optimizer=None,
        loss_function=None
    ):

        self.model = model

        self.optimizer = (
            optimizer
            if optimizer is not None
            else Adam(learning_rate=0.001)
        )

        self.loss_function = (
            loss_function
            if loss_function is not None
            else CrossEntropyLoss()
        )

        self.history = []
        self.global_step = 0

    def train_step(self, source_ids, decoder_input_ids, targets):

        source_ids = np.asarray(source_ids)
        decoder_input_ids = np.asarray(decoder_input_ids)
        targets = np.asarray(targets)

        if source_ids.ndim != 1:
            raise ValueError("Source IDs must be 1D")

        if decoder_input_ids.ndim != 1:
            raise ValueError("Decoder input IDs must be 1D")

        if targets.ndim != 1:
            raise ValueError("Targets must be 1D")

        if decoder_input_ids.size != targets.size:
            raise ValueError(
                "Decoder inputs and targets must have equal length"
            )

        if targets.size == 0:
            raise ValueError("Targets cannot be empty")

        # 1. Forward pass
        logits = self.model.forward(
            source_ids,
            decoder_input_ids
        )

        # 2. Calculate loss
        loss = self.loss_function.forward(
            logits,
            targets
        )

        if not np.isfinite(loss):
            raise ValueError("Training loss is not finite")

        # 3. Loss gradient
        output_gradient = self.loss_function.backward(
            logits,
            targets
        )

        # 4. Backpropagation
        self.model.backward(output_gradient)

        # 5. Collect parameters and gradients
        parameters = self.model.get_parameters()
        gradients = self.model.get_flat_gradients()

        if set(parameters) != set(gradients):
            raise ValueError(
                "Parameter and gradient keys do not match"
            )

        # 6. Validate gradients
        for name in parameters:

            if parameters[name].shape != gradients[name].shape:
                raise ValueError(
                    f"Gradient shape mismatch: {name}"
                )

            if not np.all(np.isfinite(gradients[name])):
                raise ValueError(
                    f"Non-finite gradient: {name}"
                )

        # 7. Adam update
        self.optimizer.step(
            parameters,
            gradients
        )

        self.global_step += 1

        return float(loss)

    def train(self, dataset, epochs=10):

        if epochs <= 0:
            raise ValueError("Epochs must be positive")

        if dataset is None:
            raise ValueError("Dataset cannot be None")

        dataset = list(dataset)

        if len(dataset) == 0:
            raise ValueError("Dataset cannot be empty")

        self.history = []

        self.model.train()

        try:

            for epoch in range(epochs):

                total_loss = 0.0

                for sample in dataset:

                    if len(sample) != 3:
                        raise ValueError(
                            "Each sample must contain "
                            "(source_ids, decoder_input_ids, targets)"
                        )

                    source_ids, decoder_input_ids, targets = sample

                    loss = self.train_step(
                        source_ids,
                        decoder_input_ids,
                        targets
                    )

                    total_loss += loss

                average_loss = total_loss / len(dataset)

                if not np.isfinite(average_loss):
                    raise ValueError(
                        "Average training loss is not finite"
                    )

                self.history.append(average_loss)

                print(
                    f"Epoch {epoch + 1}/{epochs} "
                    f"- Loss: {average_loss:.6f}"
                )

        finally:
            self.model.eval()

        return self.history
