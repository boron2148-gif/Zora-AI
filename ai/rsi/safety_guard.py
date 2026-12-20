class RSISafetyGuard:

    def __init__(self, minimum_score=80):
        if not isinstance(minimum_score, (int, float)):
            raise ValueError("Minimum score must be numeric")

        if not 0 <= minimum_score <= 100:
            raise ValueError("Minimum score must be between 0 and 100")

        self.minimum_score = minimum_score
        self.approval_history = []

    def check_score(self, score):
        if not isinstance(score, (int, float)):
            raise ValueError("Score must be numeric")

        if not 0 <= score <= 100:
            raise ValueError("Score must be between 0 and 100")

        return score >= self.minimum_score

    def approve_experiment(self, result):
        if not isinstance(result, dict):
            raise ValueError("Result must be a dictionary")

        success = result.get("success", False)
        score = result.get("score")

        approved = (
            success is True
            and score is not None
            and self.check_score(score)
        )

        record = {
            "type": "experiment",
            "approved": approved,
            "score": score
        }

        self.approval_history.append(record)
        return record.copy()

    def approve_version(self, score, human_approved=False):
        score_passed = self.check_score(score)

        approved = (
            score_passed
            and human_approved is True
        )

        record = {
            "type": "version",
            "approved": approved,
            "score": score,
            "human_approved": human_approved
        }

        self.approval_history.append(record)
        return record.copy()

    def get_history(self):
        return [record.copy() for record in self.approval_history]
      
