
# ZORA AI - RSI EXPERIMENT ENGINE
# Creator: Nayan Boro


class ExperimentEngine:

    def __init__(self):
        self.experiments = []
        self.next_id = 1

    def create_experiment(self, name, config):

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Experiment name is required")

        if not isinstance(config, dict):
            raise TypeError("Config must be a dictionary")

        experiment = {
            "id": self.next_id,
            "name": name.strip(),
            "config": dict(config),
            "status": "created",
            "result": None
        }

        self.experiments.append(experiment)
        self.next_id += 1

        return experiment.copy()

    def record_result(self, experiment_id, result):

        if not isinstance(result, dict):
            raise TypeError("Result must be a dictionary")

        for experiment in self.experiments:

            if experiment["id"] == experiment_id:

                if experiment["status"] != "created":
                    raise ValueError("Experiment already completed")

                experiment["result"] = dict(result)
                experiment["status"] = (
                    "success"
                    if result.get("success") is True
                    else "failed"
                )

                return experiment.copy()

        raise ValueError("Experiment not found")

    def get_experiments(self):
        return [
            {
                **experiment,
                "config": dict(experiment["config"]),
                "result": (
                    dict(experiment["result"])
                    if experiment["result"] is not None
                    else None
                )
            }
            for experiment in self.experiments
        ]

    def get_experiment(self, experiment_id):

        for experiment in self.get_experiments():
            if experiment["id"] == experiment_id:
                return experiment

        return None
