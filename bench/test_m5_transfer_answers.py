import unittest

from report_m5_transfer_answers import classify, summarize


class OutcomeTests(unittest.TestCase):
    def test_outcomes(self):
        for a,b,expected in [(True,True,"both_correct"),(True,False,"regression"),
                             (False,True,"hybrid_only_correct"),(False,False,"both_incorrect"),
                             (None,True,"reference_truncated"),(True,None,"hybrid_truncated"),
                             (None,None,"both_truncated")]:
            row = dict(reference_correct=a,hybrid_correct=b,reference_eos=a is not None,hybrid_eos=b is not None)
            self.assertEqual(classify(row),expected)

    def test_truncation_and_prompt_failure(self):
        complete = dict(reference_eos=True,hybrid_eos=True,reference_correct=True,hybrid_correct=True,
                        first_difference=None,visible_tokens_equal=True)
        short = dict(reference_eos=False,hybrid_eos=False,first_difference=None,visible_tokens_equal=None)
        result = summarize({"a":(complete,False),"b":(short,True),
                            "c":(dict(complete,first_difference=9),True)},list("abcd"))
        self.assertEqual(result["pending"],["d"])
        self.assertEqual(result["equal_through_eos"],["a"])
        self.assertEqual(result["equal_visible"],["a","c"])
        self.assertEqual(result["prompt_failures"],["a"])
        self.assertEqual(result["outcomes"]["both_truncated"],["b"])
        for bad in (["b"],["a","a"]):
            with self.assertRaises(ValueError):
                summarize({"a":(complete,True)},bad)


if __name__=="__main__":
    unittest.main()
