
from ai.rsi.evaluator import SelfEvaluator
from ai.rsi.planner import ImprovementPlanner
from ai.rsi.experiment import ExperimentEngine
from ai.rsi.benchmark import BenchmarkEngine
from ai.rsi.version_manager import VersionManager


class RSIController:

    def __init__(
        self,
        evaluator=None,
        planner=None,
        experiment_engine=None,
        benchmark_engine=None,
        version_manager=None
    ):
        self.evaluator = evaluator or SelfEvaluator()
        self.planner = planner or ImprovementPlanner()
        self.experiment_engine = experiment_engine or ExperimentEngine()
        self.benchmark_engine = benchmark_engine or BenchmarkEngine()
        self.version_manager = version_manager or VersionManager()

    def evaluate_and_plan(self, total, passed, failed):
        evaluation = self.evaluator.evaluate(
            total=total,
            passed=passed,
            failed=failed
        )

        plan = self.planner.create_plan(evaluation)

        return {
            "evaluation": evaluation,
            "plan": plan
        }

    def create_experiment(self, name, config=None):
        return self.experiment_engine.create_experiment(
            name=name,
            config=config or {}
        )

    def record_experiment_result(self, experiment_id, result):
        return self.experiment_engine.record_result(
            experiment_id,
            result
        )

    def compare_scores(self, old_score, new_score):
        return self.benchmark_engine.compare(
            old_score,
            new_score
        )

    def register_version(self, score, metadata=None):
        return self.version_manager.register_version(
            score,
            metadata
        )

    def activate_version(self, version_id):
        return self.version_manager.activate_version(version_id)

    def rollback_version(self):
        return self.version_manager.rollback()

    def get_status(self):
        return {
            "latest_evaluation": self.evaluator.get_latest_result(),
            "latest_plan": self.planner.get_latest_plan(),
            "active_version": self.version_manager.get_active_version(),
            "best_version": self.version_manager.get_best_version()
        }
