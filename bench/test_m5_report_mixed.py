"""Exercise the mixed replay comparison on two already frozen candidates."""
import contextlib
import io
import unittest

from report_m5_mixed import compare, load


class PairedReportTests(unittest.TestCase):
    def test_existing_panels(self):
        for panel, positions, recovered, regressed, failures in (
            ("fare",602,["fare_ar"],[],[]),
            ("dispatch",965,["dispatch_sv","dispatch_ja"],[],[]),
            ("development",1580,["queue_plain"],["sv"],["sv","ferry"]),
        ):
            keys = ("sv ferry code tools queue_chat queue_plain routes".split()
                    if panel=="development" else list(load(panel+"_ids")))
            with self.subTest(panel=panel), contextlib.redirect_stdout(io.StringIO()):
                result = compare(keys,("moments","sweep"))
                self.assertEqual(result["sweep"]["positions"],positions)
                self.assertEqual(result["sweep"]["failed"],failures)
                self.assertEqual(result["recoveries"],recovered)
                self.assertEqual(result["regressions"],regressed)

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError,"repeated fixture"):
            compare(["sv","sv"])


if __name__=="__main__":
    unittest.main()
