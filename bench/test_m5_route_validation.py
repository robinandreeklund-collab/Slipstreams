"""Prevent corrupted expert IDs from inflating route coverage."""
import unittest
import numpy as np
from report_m5_paired import validate_routes


class RouteTests(unittest.TestCase):
    def test_shared_experts_across_tokens(self):
        routes = np.tile(np.arange(511,501,-1,dtype=np.int64),(2,1))
        np.testing.assert_array_equal(validate_routes(routes,2),routes)

    def test_bad_routes(self):
        routes = np.arange(10).reshape(1,10)
        for bad in (routes[:,:9],routes.astype(float),routes-1,routes+503,
                    routes%9,np.tile(routes,(2,1))):
            with self.subTest(routes=bad), self.assertRaises(ValueError):
                validate_routes(bad,1)


if __name__=="__main__":
    unittest.main()
