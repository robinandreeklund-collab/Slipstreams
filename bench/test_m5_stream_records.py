"""No model data needed for pilot record tests."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from m5_stream_records import location,read,save


class RecordTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.blob = bytes(range(256))
        self.row = dict(bytes=len(self.blob),sha256=hashlib.sha256(self.blob).hexdigest())

    def test_roundtrip(self):
        for _ in range(2):
            save(self.blob,self.row,self.root)
        self.assertEqual(read(self.row,self.root),self.blob)
        self.assertEqual(len(list(self.root.iterdir())),1)

    def test_identity(self):
        for bad in (dict(self.row,bytes=0),dict(self.row,sha256="../"+"0"*61),
                    dict(self.row,bytes=3203073),dict(self.row,sha256="0"*64)):
            with self.assertRaises(ValueError):
                save(self.blob,bad,self.root)
        self.assertFalse(list(self.root.iterdir()))

    def test_reject_corruption_without_replacement(self):
        path = location(self.row,self.root)
        for data in (self.blob[:-1],self.blob[::-1],self.blob+b"x"):
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                read(self.row,self.root)
            with self.assertRaises(ValueError):
                save(self.blob,self.row,self.root)
            self.assertEqual(path.read_bytes(),data)


if __name__=="__main__":
    unittest.main()
