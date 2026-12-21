import unittest
import numpy as np

from src.benchmark import POLICIES, episodes, summarize
from src.environment.task_loader import Task
from src.evaluation.metrics import evaluate
from scripts.check_standard import verify_episode
from scripts.standard_coverage import describe


class Stub:
    questions = ("a", "b", "c")
    eligible = set(questions)
    mapping = {"a": 0, "b": 1, "c": 2}
    actions = probes = {"k": ("a", "b"), "j": ("c",)}

    def initialize(self, questions, responses):
        assert questions == ("a",) and responses == (1,)
        return 0

    def predict(self, state):
        return np.array([[.4 if state == 0 else .8, .6, .9]])

    def diagnose(self, p):
        return {"k": float(p[0, 0]), "j": .9}

    def advance(self, state, question, response):
        return state + 1


class BenchmarkTest(unittest.TestCase):
    tasks = (Task("w", "s", ("a",), (1,), ("k", "j"), (("k", .4), ("j", .9)), 1),)

    def run_cases(self, feedback="bernoulli"):
        return list(episodes(Stub(), self.tasks, POLICIES, 10, [42, 43], feedback))

    def test_fixed_horizon_and_replay(self):
        rows = self.run_cases()
        self.assertEqual(rows, self.run_cases())
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual(row["first_success_step"], 1)
            self.assertEqual(len(row["trace"]), 10)
            self.assertEqual(row["ep"], 1)
            self.assertAlmostEqual(sum(t["reward"] for t in row["trace"]), row["continuous_gain"])
            if row["policy"] == "weakest":
                self.assertTrue(all(t["question"] in ("a", "b") for t in row["trace"]))

    def test_ep_is_not_final_mastery(self):
        start = {i: float(i < 4) for i in range(8)}
        end = {i: float(i < 7) for i in range(8)}
        result = evaluate(start, end, tuple(start))
        self.assertEqual(result["ep"], .75)
        self.assertEqual(result["target_mastery_rate"], .875)

    def test_denominators_and_rounding(self):
        # Two disjoint source windows can belong to the same student.
        rows = [{"student_id": "s", "window_length": n, "history_end": 6*n//10,
                 "target_start": 8*n//10} for n in (200, 23)]
        self.assertEqual(describe(rows), dict(windows=2, students=1, interactions=223,
                                             prefix=133, hidden=45, suffix=45))

    def test_verify_feedback_and_score(self):
        row = self.run_cases()[0]
        task = {"student_id": "s", "history_end": 1, "targets": ["k", "j"],
                "initial_target_proxy": {"k": .4, "j": .9}}
        verify_episode(row, task, 10, "bernoulli")
        with self.assertRaises(ValueError):
            verify_episode(dict(row, ep=.25), task, 10, "bernoulli")
        row["trace"][0]["response"] ^= 1
        with self.assertRaises(ValueError):
            verify_episode(row, task, 10, "bernoulli")

    def test_seeds_are_not_students(self):
        rows = self.run_cases()
        def aggregate(data):
            return summarize(data, self.tasks, list(POLICIES), [42, 43], 10, "bernoulli")
        self.assertEqual(aggregate(rows)["scores"]["random"]["ep"]["windows"], 1)
        for invalid in (rows[1:], rows + rows[:1], self.run_cases("threshold")):
            with self.assertRaises(ValueError):
                aggregate(invalid)

    def test_no_access_to_future_or_simulator(self):
        class Policy:
            def __init__(self, resources, seed, task_id):
                assert not hasattr(resources, "model")
            def select(self, obs):
                assert len(obs["history_questions"]) == 11 - obs["remaining_budget"]
                assert not ({"suffix", "future", "initial_target_proxy", "model"} & obs.keys())
                return "a"
        row, = episodes(Stub(), self.tasks, {"custom": Policy}, 10, [42], "threshold")
        self.assertEqual(row["trace"][0]["response"], 0)
        self.assertEqual(row["trace"][1]["response"], 1)

    def test_illegal_actions(self):
        class Bad:
            def __init__(self, *args):
                pass
            def select(self, obs):
                return action
        for action in (["a", "b"], "unknown", None):
            with self.assertRaises(ValueError):
                list(episodes(Stub(), self.tasks, {"bad": Bad}, 10, [42], "threshold"))
