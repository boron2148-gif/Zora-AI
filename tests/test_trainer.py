
import unittest
import numpy as np

from ai.transformer_model import TransformerModel
from ai.trainer import Trainer
from ai.adam import Adam
from ai.loss import CrossEntropyLoss


class TestTrainer(unittest.TestCase):

    def setUp(self):

        np.random.seed(42)

        self.model = TransformerModel(
            vocab_size=10,
            dimension=4,
            num_heads=2,
            hidden_size=8,
            num_layers=1,
            max_length=8,
            dropout_rate=0.0
        )

        self.optimizer = Adam(
            learning_rate=0.001
        )

        self.loss = CrossEntropyLoss()

        self.trainer = Trainer(
            self.model,
            self.optimizer,
            self.loss
        )

        self.source_ids = np.array([1, 2, 3])
        self.decoder_ids = np.array([4, 5, 6])
        self.targets = np.array([5, 6, 7])

    def test_train_step_returns_loss(self):

        loss = self.trainer.train_step(
            self.source_ids,
            self.decoder_ids,
            self.targets
        )

        self.assertTrue(np.isfinite(loss))
        self.assertGreaterEqual(loss, 0)

    def test_train_step_updates_parameters(self):

        original = {
            name: value.copy()
            for name, value in
            self.model.get_parameters().items()
        }

        self.trainer.train_step(
            self.source_ids,
            self.decoder_ids,
            self.targets
        )

        updated = self.model.get_parameters()

        changed = any(
            not np.array_equal(original[name], updated[name])
            for name in original
        )

        self.assertTrue(changed)

    def test_global_step_increments(self):

        self.trainer.train_step(
            self.source_ids,
            self.decoder_ids,
            self.targets
        )

        self.assertEqual(
            self.trainer.global_step,
            1
        )

    def test_multiple_epochs(self):

        dataset = [
            (
                self.source_ids,
                self.decoder_ids,
                self.targets
            )
        ]

        history = self.trainer.train(
            dataset,
            epochs=3
        )

        self.assertEqual(len(history), 3)

        for loss in history:
            self.assertTrue(np.isfinite(loss))

    def test_empty_dataset_rejected(self):

        with self.assertRaises(ValueError):
            self.trainer.train([], epochs=2)

    def test_invalid_epochs_rejected(self):

        with self.assertRaises(ValueError):
            self.trainer.train(
                [
                    (
                        self.source_ids,
                        self.decoder_ids,
                        self.targets
                    )
                ],
                epochs=0
            )

    def test_model_returns_to_eval_mode(self):

        dataset = [
            (
                self.source_ids,
                self.decoder_ids,
                self.targets
            )
        ]

        self.trainer.train(dataset, epochs=1)

        self.assertFalse(self.model.training)


if __name__ == "__main__":
    unittest.main()
