import unittest
from src.evaluation.metrics import evaluate

class MetricsTest(unittest.TestCase):
    def test_negative_ep_and_mastery_accounting(self):
        x=evaluate({"a":.5,"b":.4},{"a":.49,"b":.4},("a","b"))
        self.assertEqual(x["ep"],-1)
        self.assertEqual(x["lost_mastered"],1)
        self.assertEqual(x["newly_mastered"],0)
    def test_threshold(self):
        x=evaluate({"a":.49},{"a":.5},("a",))
        self.assertEqual(x["ep"],1)
        self.assertTrue(x["success"])
    def test_all_mastered(self):
        self.assertIsNone(evaluate({"a":.5},{"a":.6},("a",))["ep"])
    def test_unknown(self):
        with self.assertRaises(ValueError):evaluate({"a":None},{"a":.6},("a",))
if __name__=="__main__":unittest.main()
