import copy
import unittest
from report_m5_cuda_direct import compare,load


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.old = load("cuda_sweep")["cases"]
        self.new = copy.deepcopy(self.old)
        for case in self.new.values():
            rows = case["comparisons"]
            for key in ("w1","w2","hidden","w2_direct_input","activation_effect","chained","direct_codec"):
                rows[key] = rows["cpu_codec"].copy()

    def test_control(self):
        result = compare(self.old,self.new)
        self.assertEqual(result["calls"],588)
        self.assertAlmostEqual(result["sweep"]["relative_l2"],.13580,places=5)
        self.assertEqual(result["mixed"]["direct_codec"],result["sweep"])
        self.assertEqual(result["higher_error"],[])
        self.new["fare_en"]["comparisons"]["direct_codec"]["sse"] += 1
        self.assertEqual(compare(self.old,self.new)["higher_error"],["fare_en"])

    def test_drift(self):
        self.new["fare_en"]["comparisons"]["direct_codec"]["energy"] += 1
        with self.assertRaisesRegex(ValueError,"baseline"):
            compare(self.old,self.new)


if __name__=="__main__":
    unittest.main()
