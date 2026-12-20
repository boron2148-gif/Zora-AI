
import os
import pickle


class CheckpointManager:

    def __init__(self, checkpoint_dir="checkpoints"):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def save_checkpoint(self, name, state):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Checkpoint name cannot be empty")

        if not isinstance(state, dict):
            raise ValueError("Checkpoint state must be a dictionary")

        filename = f"{name}.pkl"
        path = os.path.join(self.checkpoint_dir, filename)

        with open(path, "wb") as file:
            pickle.dump(state, file)

        return path

    def load_checkpoint(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Checkpoint name cannot be empty")

        filename = f"{name}.pkl"
        path = os.path.join(self.checkpoint_dir, filename)

        if not os.path.isfile(path):
            raise FileNotFoundError("Checkpoint not found")

        with open(path, "rb") as file:
            return pickle.load(file)

    def list_checkpoints(self):
        if not os.path.isdir(self.checkpoint_dir):
            return []

        return sorted(
            filename[:-4]
            for filename in os.listdir(self.checkpoint_dir)
            if filename.endswith(".pkl")
            and os.path.isfile(
                os.path.join(self.checkpoint_dir, filename)
            )
        )

    def delete_checkpoint(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Checkpoint name cannot be empty")

        path = os.path.join(self.checkpoint_dir, f"{name}.pkl")

        if not os.path.isfile(path):
            raise FileNotFoundError("Checkpoint not found")

        os.remove(path)
        return True
