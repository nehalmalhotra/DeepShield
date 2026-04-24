import time

class BehaviorTracker:
    def __init__(self):
        self.blinks = 0
        self.start_time = time.time()
        self.reaction_times = []

    def record_blink(self):
        self.blinks += 1

    def record_reaction(self, t):
        self.reaction_times.append(t)

    def get_metrics(self):
        duration = time.time() - self.start_time

        return {
            "blink_rate": self.blinks / duration,
            "avg_reaction": sum(self.reaction_times) / len(self.reaction_times) if self.reaction_times else 0
        }