"""Small controls for completion checks without loading the model."""
import unittest

from check_m5_answer import agreement, correct, visible


class AnswerTests(unittest.TestCase):
    def test_completion(self):
        self.assertEqual(visible([34,1099,35,1025,2]),[1025])
        self.assertEqual(visible([1025,2]),[1025])
        for bad in ([34,2],[35,2],[2,2],[1],[]):
            with self.assertRaises(ValueError):
                visible(bad)

    def test_divergence_and_truncation(self):
        self.assertFalse(agreement([1],[1],False)["equal_through_eos"])
        self.assertEqual(agreement([1,2],[1,3],True)["first_difference"],1)
        with self.assertRaises(ValueError):
            agreement([1,2],[1],True)

    def test_exact_answers(self):
        self.assertTrue(correct("sv","235"))
        self.assertFalse(correct("sv","234"))
        self.assertTrue(correct("code","items[-1]"))
        self.assertFalse(correct("code","items[1]"))
        self.assertTrue(correct("tool",'{"name":"lookup","id":714}'))
        self.assertFalse(correct("tool",'{"name":"cancel","id":714}'))


if __name__ == "__main__":
    unittest.main()
