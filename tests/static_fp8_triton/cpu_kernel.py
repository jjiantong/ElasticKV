"""Small NumPy executor for the *actual* Triton Python functions.

This is not a Triton compiler/interpreter and says nothing about GPU lowering.
It executes their addressing, masks and arithmetic on CPU arrays. No vLLM,
Triton runtime, CUDA/NVML, native extension or FlashInfer import occurs.
"""

import ast
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class Tensor(np.ndarray):
    def to(self, dtype, bitcast=False):
        result = self.view(dtype) if bitcast else self.astype(dtype)
        return tensor(result)

    def stride(self, index=None):
        strides = tuple(s // self.itemsize for s in self.strides)
        return strides if index is None else strides[index]

    def element_size(self):
        return self.itemsize


def tensor(value, dtype=None):
    return np.asarray(value, dtype=dtype).view(Tensor)


class Pointer:
    def __init__(self, array, offsets=0):
        self.array = array
        self.offsets = offsets

    def __add__(self, offset):
        return Pointer(self.array, self.offsets + offset)


def pointer(array):
    root = array
    while isinstance(root.base, np.ndarray):
        root = root.base
    offset = (array.ctypes.data - root.ctypes.data) // array.itemsize
    return Pointer(np.asarray(root).reshape(-1), offset)


class Language:
    constexpr = object
    int1, int32, int64 = np.bool_, np.int32, np.int64
    uint16, float16, float32 = np.uint16, np.float16, np.float32

    def __init__(self):
        self.index = (0, 0, 0)

    def program_id(self, axis):
        return tensor(self.index[axis], np.int32)

    @staticmethod
    def cast(value, dtype, bitcast=False):
        return tensor(value).to(dtype, bitcast)

    @staticmethod
    def arange(start, end):
        return tensor(np.arange(start, end, dtype=np.int32))

    @staticmethod
    def full(shape, value, dtype):
        return tensor(np.full(shape, value, dtype=dtype))

    @staticmethod
    def zeros(shape, dtype):
        return tensor(np.zeros(shape, dtype=dtype))

    @staticmethod
    def load(ptr, mask=True, other=0):
        offsets, mask = np.broadcast_arrays(np.asarray(ptr.offsets), mask)
        selected = offsets[mask].astype(np.int64)
        if np.any(selected < 0) or np.any(selected >= ptr.array.size):
            raise IndexError("Unmasked out-of-bounds kernel load")
        result = np.full(offsets.shape, other, dtype=ptr.array.dtype)
        result[mask] = ptr.array[selected]
        return tensor(result)

    @staticmethod
    def store(ptr, value, mask=True):
        offsets, value, mask = np.broadcast_arrays(ptr.offsets, value, mask)
        selected = offsets[mask].astype(np.int64)
        if np.any(selected < 0) or np.any(selected >= ptr.array.size):
            raise IndexError("Unmasked out-of-bounds kernel store")
        ptr.array[selected] = value[mask]

    @staticmethod
    def dot(a, b):
        return tensor(np.asarray(a, np.float32) @ np.asarray(b, np.float32))

    @staticmethod
    def where(condition, a, b):
        return tensor(np.where(condition, a, b))

    @staticmethod
    def maximum(a, b):
        return tensor(np.maximum(a, b))

    @staticmethod
    def minimum(a, b):
        return tensor(np.minimum(a, b))

    @staticmethod
    def exp(value):
        return tensor(np.exp(np.asarray(value, np.float32)))

    @staticmethod
    def sqrt(value):
        return tensor(np.sqrt(value))

    @staticmethod
    def max(value, axis=None):
        return tensor(np.max(value, axis=axis))

    @staticmethod
    def sum(value, axis=None):
        return tensor(np.sum(value, axis=axis))


class Kernel:
    def __init__(self, function, language, calls):
        self.function, self.language, self.calls = function, language, calls

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.calls.append((self.function.__name__, kwargs.copy()))
            args = {
                key: pointer(value) if isinstance(value, np.ndarray) else value
                for key, value in kwargs.items()
            }
            for index in itertools.product(*(range(n) for n in grid)):
                self.language.index = index + (0,) * (3 - len(index))
                self.function(**args)

        return launch


def functions_from(path, namespace):
    module = ast.parse(path.read_text())
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef)]
    for node in functions:
        node.decorator_list = []
    code = ast.Module(body=functions, type_ignores=[])
    exec(compile(code, str(path), "exec"), namespace)


def load_kernels():
    language, calls = Language(), []
    namespace = {
        "tl": language,
        "torch": SimpleNamespace(float16=np.dtype("float16"), uint8=np.dtype("uint8")),
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
        "float8_info": SimpleNamespace(min=-448.0, max=448.0),
    }
    functions_from(ROOT / "vllm/v1/attention/ops/static_fp8.py", namespace)
    functions_from(
        ROOT / "vllm/v1/attention/ops/triton_unified_attention.py", namespace
    )
    for name in (
        "kernel_unified_attention_2d",
        "kernel_unified_attention_3d",
        "reduce_segments",
    ):
        namespace[name] = Kernel(namespace[name], language, calls)
    return namespace, calls
