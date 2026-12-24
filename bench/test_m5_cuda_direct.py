"""Separate projection and activation rounding effects without using CUDA."""
import unittest
import torch

from check_m5_cuda_direct import compare


class SquaredRelu:
    @staticmethod
    def relu2(x):
        return torch.relu(x).square()


class DirectTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.ones(1,32)
        self.w1 = torch.cat((torch.eye(32),torch.eye(32)))
        self.w2 = torch.eye(32,64)
        self.w = (self.w1,self.w2)

    def test_exact(self):
        def apply(x,m):
            return x@self.w[int(m==32)].T
        rows = compare(SquaredRelu,self.x,self.w,self.w,apply)
        self.assertTrue(all(r["sse"]==0 for r in rows.values()))

    def boundary(self,damage):
        # Squaring straddles the E4M3 midpoint between 1 and 1.125.
        self.x[0,0] = 1.0625**.5-1e-6
        calls = []
        def apply(x,m):
            calls.append(m)
            result = x@self.w[int(m==32)].T
            if m==64:
                result[0,0] += 2e-6
            if damage and len(calls)==3:
                result[0,1] += .2
            return result
        rows = compare(SquaredRelu,self.x,self.w,self.w,apply)
        self.assertEqual(calls,[64,32,32])
        return rows

    def test_rounding(self):
        rows = self.boundary(False)
        self.assertEqual(rows["hidden"]["changed"],1)
        self.assertEqual(rows["w2_direct_input"]["sse"],0)
        self.assertGreater(rows["activation_effect"]["sse"],0)
        self.assertEqual(rows["activation_effect"],rows["chained"])

    def test_second_input_corruption(self):
        with self.assertRaisesRegex(ValueError,"projection"):
            self.boundary(True)


if __name__=="__main__":
    unittest.main()
