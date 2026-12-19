
import numpy as np


class CrossEntropyLoss:

    def forward(self, logits, targets):

        logits = np.asarray(logits, dtype=float)
        targets = np.asarray(targets)

        if logits.ndim != 2:
            raise ValueError("Logits must be a 2D array")

        if targets.ndim != 1:
            raise ValueError("Targets must be a 1D array")

        if logits.shape[0] == 0:
            raise ValueError("Batch cannot be empty")

        if logits.shape[0] != targets.shape[0]:
            raise ValueError("Batch size mismatch")

        if logits.shape[1] == 0:
            raise ValueError("Classes cannot be empty")

        if not np.issubdtype(targets.dtype, np.integer):
            raise ValueError("Targets must be integers")

        if np.any(targets < 0) or np.any(
            targets >= logits.shape[1]
        ):
            raise ValueError("Invalid target class")

        if not np.all(np.isfinite(logits)):
            raise ValueError("Logits must be finite")

        shifted = logits - np.max(
            logits, axis=1, keepdims=True
        )

        log_sum_exp = np.log(
            np.sum(np.exp(shifted), axis=1)
        )

        correct_scores = shifted[
            np.arange(len(targets)), targets
        ]

        losses = log_sum_exp - correct_scores

        return float(np.mean(losses))


    def backward(self, logits, targets):

        logits = np.asarray(logits, dtype=float)
        targets = np.asarray(targets)

        if logits.ndim != 2 or targets.ndim != 1:
            raise ValueError("Invalid input dimensions")

        if logits.shape[0] == 0:
            raise ValueError("Batch cannot be empty")

        if logits.shape[0] != targets.shape[0]:
            raise ValueError("Batch size mismatch")

        if logits.shape[1] == 0:
            raise ValueError("Classes cannot be empty")

        if not np.issubdtype(targets.dtype, np.integer):
            raise ValueError("Targets must be integers")

        if np.any(targets < 0) or np.any(
            targets >= logits.shape[1]
        ):
            raise ValueError("Invalid target class")

        if not np.all(np.isfinite(logits)):
            raise ValueError("Logits must be finite")

        shifted = logits - np.max(
            logits, axis=1, keepdims=True
        )

        exp_scores = np.exp(shifted)

        probabilities = exp_scores / np.sum(
            exp_scores, axis=1, keepdims=True
        )

        probabilities[
            np.arange(len(targets)), targets
        ] -= 1

        return probabilities / len(targets)
