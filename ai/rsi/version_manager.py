
# ZORA AI - VERSION MANAGER
# Creator: Nayan Boro


class VersionManager:

    def __init__(self):
        self.versions = []
        self.active_version = None
        self.next_version = 1

    def register_version(self, score, metadata=None):

        if not isinstance(score, (int, float)):
            raise TypeError("Score must be numeric")

        if not 0 <= score <= 100:
            raise ValueError("Score must be between 0 and 100")

        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("Metadata must be a dictionary")

        version = {
            "version": self.next_version,
            "score": score,
            "metadata": dict(metadata or {})
        }

        self.versions.append(version)
        self.next_version += 1

        if self.active_version is None:
            self.active_version = version["version"]

        return version.copy()

    def activate_version(self, version_id):

        for version in self.versions:

            if version["version"] == version_id:
                self.active_version = version_id
                return version.copy()

        raise ValueError("Version not found")

    def rollback(self):

        if len(self.versions) < 2:
            raise ValueError("No previous version available")

        active_index = next(
            (
                index
                for index, version in enumerate(self.versions)
                if version["version"] == self.active_version
            ),
            None
        )

        if active_index is None or active_index == 0:
            raise ValueError("No previous version available")

        previous = self.versions[active_index - 1]
        self.active_version = previous["version"]

        return previous.copy()

    def get_best_version(self):

        if not self.versions:
            return None

        return max(
            self.versions,
            key=lambda version: version["score"]
        ).copy()

    def get_history(self):

        return [
            {
                **version,
                "metadata": dict(version["metadata"])
            }
            for version in self.versions
        ]

    def get_active_version(self):

        for version in self.versions:
            if version["version"] == self.active_version:
                return version.copy()

        return None
