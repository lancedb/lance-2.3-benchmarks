"""Read only data containers and NumPy arrays from the OXE mirror."""
import io
import pickle
import numpy as np

_np_core = getattr(np, "_core", None) or np.core


class DataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): _np_core.multiarray._reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): _np_core.multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): _np_core.multiarray.scalar,
            ("numpy._core.multiarray", "scalar"): _np_core.multiarray.scalar,
            ("numpy.core.numeric", "_frombuffer"): _np_core.numeric._frombuffer,
            ("numpy._core.numeric", "_frombuffer"): _np_core.numeric._frombuffer,
        }
        if (module, name) not in allowed:
            raise ValueError(f"Unsupported pickle global: {module}.{name}")
        return allowed[(module, name)]


def load(data):
    return DataUnpickler(io.BytesIO(data)).load()


def describe(value):
    if isinstance(value, dict):
        return {k: describe(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "shape": value.shape}
    if isinstance(value, (list, tuple)):
        return {"length": len(value), "first": describe(value[0]) if value else None}
    if isinstance(value, bytes):
        return {"bytes": len(value)}
    return {"type": type(value).__name__, "value": str(value)[:120]}
