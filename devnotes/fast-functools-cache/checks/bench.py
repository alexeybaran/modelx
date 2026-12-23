"""Historical country-product checksum. Preserve the original policy keys."""
import hashlib


def checksum(frames,keys):
    import numpy as np
    h=hashlib.sha256()
    for k,f in zip(keys,frames,strict=True):
        arr=f.to_numpy(dtype='<f8')
        assert arr.size and np.isfinite(arr).all()
        meta=(k,arr.shape,f.columns.tolist(),f.index.tolist(),f.columns.names,
              f.index.names,f.dtypes.astype(str).to_list())
        h.update(repr(meta).encode())
        h.update(arr.tobytes())
    return h.hexdigest(),sum(f.size for f in frames)
