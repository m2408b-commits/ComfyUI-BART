"""Float32 channel product mean without materializing a full product tensor.
Preserves channel-axis accumulation for tested C-major inputs. Other
layouts/types use the original reduction for conservative parity."""
import numpy as np

def product_mean(a,b):
    if (a.dtype!=np.float32 or b.dtype!=np.float32 or a.shape!=b.shape
        or a.ndim!=4 or a.strides[-1]!=4 or b.strides[-1]!=4
        or a.strides[1]<a.shape[2]*a.shape[3]*4
        or b.strides[1]<b.shape[2]*b.shape[3]*4
        or a.strides[0]<a.shape[1]*a.strides[1]
        or b.strides[0]<b.shape[1]*b.strides[1]):
        return (a*b).mean(axis=0)
    return np.einsum('i...,i...->...',a,b,optimize=False)/np.float32(a.shape[0])
