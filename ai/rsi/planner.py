
# ZORA AI - RSI IMPROVEMENT PLANNER
# Creator: Nayan Boro


class ImprovementPlanner:

    def __init__(self, target_score=95.0):

        if not 0 < target_score <= 100:
            raise ValueError("Target score must be between 0 and 100")

        self.target_score = target_score
        self.plans = []

    def create_plan(self, evaluation):

        required = {"score", "status", "total", "passed", "failed"}

        if not isinstance(evaluation, dict):
            raise TypeError("Evaluation must be a dictionary")

        if not required.issubset(evaluation):
            raise ValueError("Invalid evaluation data")

        score = evaluation["score"]

        if not isinstance(score, (int, float)) or not 0 <= score <= 100:
            raise ValueError("Invalid evaluation score")

        if score >= self.target_score:
            plan = {
                "action": "maintain",
                "reason": "Target performance achieved",
                "score": score
            }

        else:
            plan = {
                "action": "improve",
                "reason": "Performance is below target",
                "score": score,
                "suggestions": [
                    "Review failed test cases",
                    "Identify weak components",
                    "Prepare better training data",
                    "Run controlled experiments",
                    "Compare model performance"
                ]
            }

        self.plans.append(plan)

        return plan

    def get_plans(self):
        return list(self.plans)

    def get_latest_plan(self):

        if not self.plans:
            return None

        return self.plans[-1]
