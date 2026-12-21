"""Lossless E8M0 scale range check. Code nibbles are left untouched."""
import json,struct
from pathlib import Path
import numpy as np
import sys
release=Path(sys.argv[1])
index=json.loads((release/'consolidated.safetensors.index.json').read_text('utf8'))['weight_map']
headers={}
def scales(name):
    file=release/index[name]
    with file.open('rb') as f:
        if file not in headers:
            n=struct.unpack('<Q',f.read(8))[0]
            headers[file]=8+n,json.loads(f.read(n))
        offset,h=headers[file]
        a,b=h[name]['data_offsets']
        assert h[name]['dtype']=='U8'
        f.seek(offset+a)
        v=np.frombuffer(f.read(b-a),np.uint8)
        assert v.size==98304
        return v

def encode(x, bits):
    # Fixed 256-scale groups. Bitmap, minima, packed deltas, then raw exceptions.
    lo=x.min(axis=1)
    can=(x.max(axis=1)-lo)<(1<<bits)
    delta=x[can]-lo[can,None]
    shifts=np.arange(bits,dtype=np.uint8)
    payload=np.packbits(((delta[:,:,None]>>shifts)&1).reshape(-1))
    return b''.join(a.tobytes() for a in (np.packbits(can),lo[can],payload,x[~can]))

def decode(data, bits, groups):
    view=np.frombuffer(data,np.uint8)
    off=(groups+7)//8
    mask=np.unpackbits(view[:off])[:groups].astype(bool)
    n=int(mask.sum())
    lo=view[off:off+n]
    off+=n
    size=n*32*bits
    shifts=np.arange(bits,dtype=np.uint8)
    delta=(np.unpackbits(view[off:off+size]).reshape(n,256,bits)<<shifts).sum(axis=2)
    result=np.empty((groups,256),np.uint8)
    result[mask]=delta+lo[:,None]
    result[~mask]=view[off+size:].reshape(groups-n,256)
    return result,n

for bits in (2,3,4):
    total=0;ok=0;raw=0;blocks=0
    for layer in [5,7,12,21,30,34,41,50,59,66]:
        for e in [0,127,255,511]:
            for mat in ['w1','w2']:
                x=scales(f'layers.{layer}.experts.{e}.{mat}.weight_scale').reshape(-1,256)
                data=encode(x,bits)
                decoded,n=decode(data,bits,len(x))
                if not np.array_equal(decoded,x):
                    raise ValueError((layer,e,mat,bits))
                total+=len(data)
                ok+=n;raw+=x.nbytes;blocks+=len(x)
    print(bits,'bits packed blocks',ok,'of',blocks,'scale bytes',total,'original',raw,'expert savings pct %.3f'%(100*(raw-total)/(17*raw)))
