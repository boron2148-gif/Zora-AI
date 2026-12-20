
class TrainingMonitor:

    def __init__(self):
        self.history = []
        self.best_loss = None

    def record_epoch(
        self,
        epoch,
        training_loss,
        validation_loss=None
    ):
        if not isinstance(epoch, int) or epoch <= 0:
            raise ValueError("Epoch must be a positive integer")

        if not isinstance(training_loss, (int, float)):
            raise ValueError("Training loss must be numeric")

        if training_loss < 0:
            raise ValueError("Training loss cannot be negative")

        if validation_loss is not None:
            if not isinstance(validation_loss, (int, float)):
                raise ValueError("Validation loss must be numeric")

            if validation_loss < 0:
                raise ValueError("Validation loss cannot be negative")

        record = {
            "epoch": epoch,
            "training_loss": float(training_loss),
            "validation_loss": (
                float(validation_loss)
                if validation_loss is not None
                else None
            )
        }

        self.history.append(record)

        if (
            self.best_loss is None
            or training_loss < self.best_loss
        ):
            self.best_loss = float(training_loss)

        return record.copy()

    def get_history(self):
        return [record.copy() for record in self.history]

    def get_latest(self):
        if not self.history:
            return None

        return self.history[-1].copy()

    def get_best_loss(self):
        return self.best_loss

    def reset(self):
        self.history.clear()
        self.best_loss = None
        return True

    def get_epoch_count(self):
        return len(self.history)
