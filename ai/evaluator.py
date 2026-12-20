
import numpy as np

from ai.loss import CrossEntropyLoss


class Evaluator:

    def __init__(self, loss_function=None):
        self.loss_function = loss_function or CrossEntropyLoss()

    def evaluate(self, model, dataset):

        if not dataset:
            raise ValueError("Dataset cannot be empty")

        was_training = getattr(model, "training", False)

        total_loss = 0.0
        total_correct = 0
        total_tokens = 0

        model.eval()

        try:
            for sample in dataset:

                if len(sample) != 3:
                    raise ValueError(
                        "Each sample must contain "
                        "(source_ids, decoder_input_ids, targets)"
                    )

                source_ids, decoder_input_ids, targets = sample

                targets = np.asarray(targets, dtype=np.int64)

                if targets.ndim != 1 or targets.size == 0:
                    raise ValueError("Targets must be a non-empty 1D array")

                logits = model.forward(
                    source_ids,
                    decoder_input_ids
                )

                logits = np.asarray(logits)

                if logits.ndim != 3:
                    raise ValueError(
                        "Model output must have shape "
                        "(batch, sequence, vocab)"
                    )

                if logits.shape[0] != 1:
                    raise ValueError("Expected batch size 1")

                predictions = logits[0]

                if predictions.shape[0] != targets.shape[0]:
                    raise ValueError(
                        "Prediction and target lengths do not match"
                    )

                if not np.all(np.isfinite(predictions)):
                    raise ValueError("Model produced non-finite logits")

                loss = self.loss_function.forward(
                    predictions,
                    targets
                )

                if not np.isfinite(loss):
                    raise ValueError("Evaluation loss is not finite")

                predicted_ids = np.argmax(predictions, axis=-1)

                total_correct += int(
                    np.sum(predicted_ids == targets)
                )

                total_tokens += targets.size
                total_loss += float(loss)

        finally:
            if was_training:
                model.train()
            else:
                model.eval()

        return {
            "loss": total_loss / len(dataset),
            "accuracy": total_correct / total_tokens,
            "correct_tokens": total_correct,
            "total_tokens": total_tokens
        }
