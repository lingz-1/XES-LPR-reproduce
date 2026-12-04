import unittest
from src.policies.random_policy import RandomPolicy
from src.policies.greedy_policy import GreedyPolicy
from src.evaluation.aggregate import cluster_summary,unpracticed_comparison

class Oracle:
    def gains(self,qs,chunk):
        return [-.2 if q=="a" else -.1 for q in qs]

class BaselineTest(unittest.TestCase):
    def test_random_reproducible(self):
        a=RandomPolicy(["b","a"],42,"t");b=RandomPolicy(["a","b"],42,"t")
        self.assertEqual([a.select({}) for _ in range(30)],[b.select({}) for _ in range(30)])
    def test_greedy_negative_and_tie(self):
        p=GreedyPolicy(["c","b","a"],Oracle())
        self.assertEqual(p.select({}),"b")
        self.assertEqual(p.last_gain,-.1)
    def test_cluster(self):
        r=[{"student_id":"a","ep":0},{"student_id":"a","ep":0},{"student_id":"b","ep":1}]
        x=cluster_summary(r,"ep",draws=100)
        self.assertAlmostEqual(x["mean"],1/3);self.assertEqual(x["student_macro"],.5)
    def test_unpracticed(self):
        a={"task_id":"t","student_id":"s","initial_target_proxy":{"k":.3},"trace":[{"question":"a"}],
           "_initial_p":{"a":.3,"b":.3,"c":.3},"_final_p":{"a":.9,"b":.9,"c":.4}}
        b={**a,"trace":[{"question":"b"}],"_final_p":{"a":.9,"b":.9,"c":.6}}
        x=unpracticed_comparison(a,b,{"k":["a","b","c"]})
        self.assertAlmostEqual(x["delta"],.2)
        self.assertIsNone(unpracticed_comparison(a,b,{"k":["a","b"]})["delta"])

if __name__=="__main__":unittest.main()
