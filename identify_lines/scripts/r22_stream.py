"""Stream a POKAZATEL block to a compact laboratory line sample."""

import bz2
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import BASE,partition,states,strengths


class Stream:
    def __init__(self):
        self.digest = hashlib.sha256()
        self.n = 0

    def seekable(self):
        return False

    def read(self,size):
        a = sys.stdin.buffer.read(size)
        self.n += len(a)
        self.digest.update(a)
        return a


def collect(b):
    # curl -fLsS URL | python r22_stream.py BLOCK
    # No local copy of the compressed transition file is needed.
    path = Path(f"data/torch{b}.npz")
    if path.exists():
        raise FileExistsError(path)
    z = states()
    e,g = z["pok"],z["g"]
    source = Stream()
    selected = []
    with bz2.BZ2File(source) as f:
        for a in pd.read_csv(f,sep=r"\s+",names=["u","l","A"],chunksize=500000):
            u,l = a.u.values,a.l.values
            s = strengths(3300.,a.A.values,g[u],e[u]-e[l],e[l],partition(BASE))
            selected.append(a[(s>=5.e-26)|(u==426250)|(l==426250)])
    d = pd.concat(selected,ignore_index=True)
    assert len(d)>1000
    if b in (7,8,15,27,32):
        assert ((d.u==426250)|(d.l==426250)).any()
    url = ("https://www.exomol.com/db/H2O/1H2-16O/POKAZATEL/"
           f"1H2-16O__POKAZATEL__{100*b:05d}-{100*b+100:05d}.trans.bz2")
    with path.open("xb") as out:
        np.savez_compressed(out,url=url,sha256=source.digest.hexdigest(),nbytes=source.n,
                            **{k:d[k].values for k in ("u","l","A")})
    print(url,source.n,source.digest.hexdigest(),len(d))


if __name__=="__main__":
    collect(int(sys.argv[1]))
