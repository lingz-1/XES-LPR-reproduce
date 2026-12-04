"""Uniform question-level baseline, independent of the simulator."""
import hashlib
import random

class RandomPolicy:
    def __init__(self,questions,seed,task_id):
        self.questions=tuple(sorted(questions))
        if not self.questions or len(set(self.questions))!=len(self.questions):
            raise ValueError("invalid action space")
        key=hashlib.sha256(f"random:{seed}:{task_id}".encode()).digest()
        self.rng=random.Random(int.from_bytes(key[:8],"big"))

    def select(self,observation):
        return self.rng.choice(self.questions)
