"""Calibration-only block restoration for frozen swept 3-bit records."""
import numpy as np


RESTORE = 11776


def block_scores(residual, gram, gain=None):
    """Residuals include MX scales. Gram is the regularized input moment."""
    groups = len(gram)
    if not groups or gram.shape!=(groups,32,32) or residual.ndim!=2 or residual.shape[1]!=32 or len(residual)%groups:
        raise ValueError("matrix geometry")
    r = residual.reshape(-1,groups,32).transpose(1,0,2).copy()
    loss = np.einsum("ijk,ijk->ij",r@gram,r).T
    if gain is not None:
        if gain.shape!=(len(loss),) or not np.isfinite(gain).all() or np.any(gain<0):
            raise ValueError("invalid row gain")
        loss *= .25*gain.mean()+.75*gain[:,None]
    if not np.isfinite(loss).all() or np.any(loss<0):
        raise ValueError("invalid score")
    return loss.ravel()


def narrow_mask(scores,count=RESTORE):
    if (scores.ndim!=1 or len(scores)%8 or count%2 or not 0<=count<len(scores)
            or not np.isfinite(scores).all() or np.any(scores<0)):
        raise ValueError("invalid block budget or scores")
    mask = np.ones(len(scores),bool)
    mask[np.argsort(-scores,kind="stable")[:count]] = False
    return mask


def payload(packed,books,selectors,triples,mask):
    """Copy the existing 12 bytes per narrow block without requantization."""
    n = len(mask)
    if (mask.dtype!=bool or mask.shape!=(n,) or n%8 or mask.sum()%2
            or packed.shape!=(n,16) or triples.shape!=(n,12) or selectors.shape!=(n,)
            or any(t.dtype!=np.uint8 for t in (packed,triples,selectors))
            or np.any(selectors>15) or len(books)!=256):
        raise ValueError("record geometry")
    ids = selectors[mask]
    return (np.packbits(mask).tobytes()+packed[~mask].tobytes()+books+
            (ids[::2] | (ids[1::2]<<4)).tobytes()+triples[mask].tobytes())


def restore(blob,packed,original,grams,gain,expert,count=RESTORE):
    """Keep the original record header format, dictionaries and compressed scales."""
    import m5_stream_pilot as codec
    decoded = codec.decode(blob,67,expert)
    _,_,_,mode,size,_,_ = codec.HEADER.unpack_from(blob)
    body = memoryview(blob)[codec.HEADER.size:]
    n = codec.N//32
    start = size+n//8
    if mode!=3 or bytes(body[size:start])!=bytes([255])*(n//8):
        raise ValueError("expected an all-narrow swept record")
    books = bytes(body[start:start+256])
    start += 256
    pairs = np.frombuffer(body[start:start+n//2],np.uint8)
    ids = np.stack((pairs&15,pairs>>4),axis=1).ravel()
    triples = np.frombuffer(body[start+n//2:],np.uint8).reshape(n,12)
    scores = []
    for i,(a,b,g) in enumerate(zip(original,decoded,grams,strict=True)):
        if tuple(a.shape)!=codec.SHAPES[i] or len(g)*32!=a.shape[1]:
            raise ValueError("wrong matrix or moment geometry")
        scores.append(block_scores((a-b).numpy().reshape(-1,32),g,gain if i==0 else None))
    mask = narrow_mask(np.concatenate(scores),count)
    raw = payload(packed,books,ids,triples,mask)
    result = codec.record(67,expert,3,bytes(body[:size]),raw)
    if len(result)!=len(blob)+count*7//2:
        raise ValueError("restoration budget drift")
    restored = codec.decode(result,67,expert)
    for a,b,c,m in zip(original,decoded,restored,np.split(mask,2),strict=True):
        expected = np.where(m[:,None],b.numpy().reshape(-1,32),a.numpy().reshape(-1,32))
        if not np.array_equal(c.numpy().reshape(-1,32).view(np.uint32),expected.view(np.uint32)):
            raise ValueError("restored block mismatch")
    if n%32==0:
        from m5_stream_rank import MixedView
        import zlib
        view = MixedView(raw,zlib.decompress(body[:size]),count)
        # Cover the matrix boundary, both widths and both selector parities.
        probes = {0,n//2-1,n//2,n-1}
        for stream in (np.flatnonzero(mask),np.flatnonzero(~mask)):
            probes.update(map(int,stream[:2]))
            probes.update(map(int,stream[-2:]))
        for g in sorted(probes):
            part,offset = divmod(g,n//2)
            dense = restored[part].numpy().reshape(-1,32)[offset]
            if not np.array_equal(view.block(g).view(np.uint32),dense.view(np.uint32)):
                raise ValueError("random access decoder drift")
    return result,int((~mask[:n//2]).sum())
