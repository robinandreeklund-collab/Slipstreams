"""Regression cases for pooled prompt scores, routed IDs and EOS reporting."""
import math
import unittest

import numpy as np

from check_m5_free_fare import validate
from check_m5_protection import check_routes
from report_m5_paired import pooled_pct


class PairedTests(unittest.TestCase):
    def test_log_space_pooling(self):
        rows = [dict(n=1,delta_nll=math.log(16)),dict(n=3,delta_nll=0)]
        self.assertAlmostEqual(pooled_pct(rows),100)
        for invalid in ([],[dict(n=0,delta_nll=1)],[dict(n=1,delta_nll=math.nan)],
                        [dict(n=1.5,delta_nll=0)]):
            with self.assertRaises(ValueError):
                pooled_pct(invalid)

    def test_unique_routes_per_position(self):
        ids = np.tile(np.arange(10),(2,1))
        check_routes(ids,2)
        for invalid in (ids.astype(float),ids[:1],ids[:,:9]):
            with self.assertRaises(ValueError):
                check_routes(invalid,2)
        for invalid in (-1,512,3):
            ids[1,9] = invalid
            with self.assertRaises(ValueError):
                check_routes(ids,2)

    def test_independent_greedy_paths(self):
        row = dict(active_experts=10,reference_steps=51,hybrid_steps=52,
                   reference_eos=True,hybrid_eos=True,reference_correct=True,
                   hybrid_correct=True,visible_tokens_equal=True,first_difference=39)
        validate(row,7)
        validate(dict(row,first_difference=0),7,True)
        with self.assertRaises(ValueError):
            validate(dict(row,first_difference=0),7)
        with self.assertRaises(ValueError):
            validate(row,7,True)
        validate(dict(row,hybrid_steps=192,hybrid_eos=False,hybrid_correct=None,
                      visible_tokens_equal=None),7)
        for changes in (dict(active_experts=6),dict(reference_eos=False),
                        dict(reference_correct=False),dict(visible_tokens_equal=None),
                        dict(first_difference=None),dict(hybrid_steps=38),
                        dict(hybrid_steps=51,first_difference=50)):
            with self.assertRaises(ValueError):
                validate({**row,**changes},7)


if __name__ == "__main__":
    unittest.main()
