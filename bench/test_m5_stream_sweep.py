"""Compare vectorized code refinement to exhaustive scalar coordinate search."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from m5_stream_moments import choose, moments, refine, ref


def test_sweep():
    rng = np.random.default_rng(952)
    codes = rng.integers(16,size=(15,32),dtype=np.uint8)
    books = rng.normal(size=(16,8)).astype(np.float16)
    gram = moments(rng.normal(size=(47,96)))
    ids,q = choose(codes,books,gram)
    result = refine(codes,books,gram,ids,q)
    assert result.dtype == np.uint8 and np.any(result!=q)
    for i,book_id in enumerate(ids):
        g = gram[i%3]
        book = books[book_id].astype(float)
        err = ref.E2M1[codes[i]]-book[q[i]]
        initial = err@g@err
        for j in range(32):
            options = np.tile(err,(8,1))
            options[:,j] = ref.E2M1[codes[i,j]]-book
            losses = np.diag(options@g@options.T)
            assert result[i,j] == losses.argmin()
            err = options[result[i,j]]
        assert err@g@err <= initial+1e-10
    assert np.array_equal(refine(codes,books,np.zeros_like(gram),ids,q),q)


if __name__=="__main__":
    test_sweep()
    print("coordinate sweep matches scalar oracle")
