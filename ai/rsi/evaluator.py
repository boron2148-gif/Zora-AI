
# ZORA AI - RSI SELF EVALUATOR
# Creator: Nayan Boro

class SelfEvaluator:

    def __init__(self):
        self.history = []

    def evaluate(self, total, passed, failed):

        if total <= 0:
            raise ValueError("Total must be positive")

        if passed < 0 or failed < 0:
            raise ValueError("Counts cannot be negative")

        if passed + failed != total:
            raise ValueError("Invalid test counts")

        score = (passed / total) * 100

        result = {
            "total": total,
            "passed": passed,
            "failed": failed,
            "score": round(score, 2),
            "status": (
                "success"
                if failed == 0
                else "needs_improvement"
            )
        }

        self.history.append(result)

        return result

    def get_history(self):
        return list(self.history)

    def get_latest_result(self):

        if not self.history:
            return None

        return self.history[-1]
