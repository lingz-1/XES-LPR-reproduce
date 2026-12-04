"""Privileged one-step continuous-gain oracle, not an ordinary policy."""
import math

class GreedyPolicy:
    def __init__(self,questions,oracle,chunk_size=256):
        self.questions=tuple(sorted(questions))
        if not self.questions or len(set(self.questions))!=len(self.questions) or chunk_size<1:
            raise ValueError("invalid greedy candidates")
        self.oracle=oracle;self.chunk_size=chunk_size
        self.last_gain=None

    def select(self,observation):
        gains=self.oracle.gains(self.questions,self.chunk_size)
        if len(gains)!=len(self.questions) or any(not math.isfinite(g) for g in gains):
            raise ValueError("invalid oracle gains")
        # Exact maximization, deterministic lexical ID tie break; no clipping
        # or random sampling, even if every action has negative gain.
        i=max(range(len(gains)),key=gains.__getitem__)
        self.last_gain=gains[i]
        return self.questions[i]
