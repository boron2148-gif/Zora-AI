
# ZORA AI - RSI BENCHMARK ENGINE
# Creator: Nayan Boro


class BenchmarkEngine:

    def __init__(self):
        self.results = []

    def compare(self, old_score, new_score):

        if not isinstance(old_score, (int, float)):
            raise TypeError("Old score must be numeric")

        if not isinstance(new_score, (int, float)):
            raise TypeError("New score must be numeric")

        if not 0 <= old_score <= 100:
            raise ValueError("Old score must be between 0 and 100")

        if not 0 <= new_score <= 100:
            raise ValueError("New score must be between 0 and 100")

        difference = new_score - old_score

        result = {
            "old_score": old_score,
            "new_score": new_score,
            "difference": round(difference, 2),
            "improved": difference > 0,
            "status": (
                "improved"
                if difference > 0
                else "unchanged"
                if difference == 0
                else "declined"
            )
        }

        self.results.append(result)

        return result

    def get_history(self):
        return [result.copy() for result in self.results]

    def get_latest_result(self):

        if not self.results:
            return None

        return self.results[-1].copy()
