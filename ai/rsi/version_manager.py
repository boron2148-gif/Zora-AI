
class VersionManager:

    def __init__(self):
        self.versions = []
        self.active_version = None
        self.next_version = 1

    def register_version(self, score, metadata=None):
        if not isinstance(score, (int, float)) or not 0 <= score <= 100:
            raise ValueError("Score must be between 0 and 100")

        version = {
            "version": self.next_version,
            "score": score,
            "metadata": metadata or {}
        }

        self.versions.append(version)

        # Newly registered version becomes active
        self.active_version = self.next_version
        self.next_version += 1

        return version.copy()

    def activate_version(self, version_id):
        for version in self.versions:
            if version["version"] == version_id:
                self.active_version = version_id
                return version.copy()

        raise ValueError("Version not found")

    def rollback(self):
        if self.active_version is None:
            raise ValueError("No active version")

        previous = [
            v for v in self.versions
            if v["version"] < self.active_version
        ]

        if not previous:
            raise ValueError("No previous version available")

        target = previous[-1]
        self.active_version = target["version"]

        return target.copy()

    def get_best_version(self):
        if not self.versions:
            return None

        return max(
            self.versions,
            key=lambda v: v["score"]
        ).copy()

    def get_history(self):
        return [v.copy() for v in self.versions]

    def get_active_version(self):
        for version in self.versions:
            if version["version"] == self.active_version:
                return version.copy()

        return None
        
