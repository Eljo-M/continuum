"""CONTINUUM inference API. Import tensor operations only when requested."""
from .host import BatchResult, Product, isolated_cpu

_TENSOR_API = ("PreparedWeight", "pack_nvfp4", "pack_nvfp4_min_error",
               "unpack_nvfp4", "nvfp4_matmul")
__all__ = ("BatchResult", "Product", "isolated_cpu", *_TENSOR_API)


def __getattr__(name):
    if name in _TENSOR_API:
        from . import _prepared
        return getattr(_prepared, name)
    raise AttributeError(name)
