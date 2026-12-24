"""Local, content-addressed pilot records for repeated CPU suffix replay."""
import hashlib
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]/".stream-lab"/"mixed"


def location(row,root):
    digest = row["sha256"]
    if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("invalid digest")
    if type(row["bytes"]) is not int or not 0<row["bytes"]<=3203072:
        raise ValueError("invalid record length")
    return root/(digest+".msp1")


def verify(blob,row):
    if len(blob)!=row["bytes"] or hashlib.sha256(blob).hexdigest()!=row["sha256"]:
        raise ValueError("pilot record drift")
    return blob


def read(row,root=ROOT):
    path = location(row,root)
    with path.open("rb") as f:
        return verify(f.read(row["bytes"]+1),row)


def save(blob,row,root=ROOT):
    path = location(row,root)
    verify(blob,row)
    root.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            temp = Path(tmp)/"record.part"
            temp.write_bytes(blob)
            try:
                path.hardlink_to(temp)
            except FileExistsError:
                pass
    if read(row,root)!=blob:
        raise ValueError("pilot cache mismatch")
