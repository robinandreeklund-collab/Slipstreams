"""Exercise mixed calibration gates using synthetic records, without weights."""
import hashlib
import json
import unittest

from check_m5_mixed import audit,load


class GateTests(unittest.TestCase):
    def setUp(self):
        self.plan = load("reserve_plan")
        self.control = load("sweep_calibration")
        self.mixed = dict(payload={"mixed":87100943},records={},errors={},improved_both=True)
        for key,source in (("plan_sha256",self.plan),("sweep_sha256",self.control)):
            self.mixed[key] = hashlib.sha256(json.dumps(source,sort_keys=True).encode()).hexdigest()
        for key,record in self.control["records"].items():
            source = record["sweep"]
            self.mixed["records"][key] = {"mixed":dict(source,baseline=source["candidate"],
                sha256=hashlib.sha256(key.encode()).hexdigest(),bytes=source["bytes"]+41216,
                restored_w1=9000,restored_w2=2776)}
        for key,record in self.control["errors"].items():
            self.mixed["errors"][key] = dict(baseline=record["candidate"],candidate=.95*record["candidate"])

    def run_audit(self):
        return audit(self.mixed,self.control,self.plan)

    def test_strict_both(self):
        self.assertTrue(self.run_audit()["passed"])
        self.mixed["improved_both"] = False
        for trace in self.mixed["errors"].values():
            original = trace["candidate"]
            for factor in (1,1.05):
                trace["candidate"] = factor*trace["baseline"]
                self.assertFalse(self.run_audit()["passed"])
            trace["candidate"] = original
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_bad_record(self):
        one,two,*_ = self.mixed["records"].values()
        old = one["mixed"]
        for change in (dict(restored_w1=9000.5,restored_w2=2775.5),dict(bytes=old["bytes"]+1),
                       dict(changed=old["changed"]+1),dict(sha256=two["mixed"]["sha256"]),
                       dict(sha256="invalid"),dict(candidate=[float("nan"),None])):
            one["mixed"] = dict(old,**change)
            with self.assertRaises(ValueError):
                self.run_audit()

    def test_stale_manifest(self):
        for key in ("plan_sha256","sweep_sha256"):
            old = self.mixed[key]
            self.mixed[key] = "0"*64
            with self.assertRaises(ValueError):
                self.run_audit()
            self.mixed[key] = old

    def test_missing(self):
        self.mixed["records"].popitem()
        with self.assertRaises(ValueError):
            self.run_audit()


if __name__=="__main__":
    unittest.main()
