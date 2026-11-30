"""Linear operators (dense/sparse), including Toeplitz-based convolution operators."""

import numpy as np
import numpy.typing as npt
from typing import Tuple, Optional
from scipy.sparse import csc_array, issparse, kron, vstack
from scipy.linalg import toeplitz

from .constants import SPARSE, DTYPE_BASE


__all__ = ["ConvolutionOperator", "AcousticStationaryOperator", "ElasticStationaryOperator",
           "OperatorBase", "effective_angle", "aki_richards_coefficients"]

dtype_base = DTYPE_BASE
sparse = SPARSE



class OperatorBase:
    def __init__(self, data: npt.NDArray[dtype_base], dtype: Optional[np.dtype] = dtype_base, sparse=sparse):
        data = csc_array(data) if sparse else np.asarray(data, dtype=dtype)
        if data.ndim != 2:
            raise ValueError(f"OperatorBase expects a 2D array, got ndim={data.ndim}, shape={data.shape}.")
        m, n = data.shape
        if m <= 0 or n <= 0:
            raise ValueError(f"Shape must be positive, got {data.shape}.")
        self.data = data
        self.shape = data.shape
        self.dtype = self.data.dtype if hasattr(self.data, "dtype") else dtype
        self.sparse = issparse(self.data) or isinstance(self.data, csc_array)
    
    @property
    def m(self) -> np.int32:
        return self.shape[0]

    @property
    def n(self) -> np.int32:
        return self.shape[1]
    
    def matvec(self, x: npt.NDArray[dtype_base]) -> npt.NDArray[dtype_base]:
        x = np.asarray(x, dtype=self.dtype)
        if x.ndim != 1 or x.shape[0] != self.n:
            raise ValueError(f"matvec: expected shape ({self.n},), got {x.shape}.")
        y = self.data @ x
        return np.asarray(y, dtype=self.dtype).reshape(-1)
    
    def rmatvec(self, x: npt.NDArray[dtype_base]) -> npt.NDArray[dtype_base]:
        x = np.asarray(x, dtype=self.dtype)
        if x.ndim != 1 or x.shape[0] != self.m:
            raise ValueError(f"rmatvec: expected ({self.m},), got {x.shape}.")
        y = self.data.T @ x
        return np.asarray(y, dtype=self.dtype).reshape(-1)

    def matmat(self, X: npt.NDArray[dtype_base]) -> npt.NDArray[dtype_base]:
        X = np.asarray(X, dtype=self.dtype)
        if X.ndim != 2 or X.shape[0] != self.n:
            raise ValueError(f"matmat: expected shape ({self.n}, k), got {X.shape}.")
        Y = self.data @ X
        return np.asarray(Y, dtype=self.dtype)
    
    def transpose(self) -> "OperatorBase":
        return OperatorBase(self.data.T, dtype=self.dtype, sparse=self.sparse)

    @property
    def T(self) -> "OperatorBase":
        return self.transpose()
    
    def to_numpy(self) -> npt.NDArray[dtype_base]:
        return self.data.toarray() if self.sparse else self.data
    
    def __matmul__(self, other):
        if isinstance(other, OperatorBase):
            return OperatorBase(self.data @ other.data, dtype=self.dtype, sparse=self.sparse or other.sparse)

        other = np.asarray(other, dtype=self.dtype)
        if other.ndim == 1:
            return self.matvec(other)
        if other.ndim == 2:
            return self.matmat(other)
        raise TypeError(f"Unsupported operand type for @: {type(other)}")

    def __rmatmul__(self, other):
        other = np.asarray(other, dtype=self.dtype)
        if other.ndim == 1:
            return self.rmatvec(other)
        if other.ndim == 2:
            return other @ self.data
        raise TypeError(f"Unsupported operand type for @: {type(other)}")

    def __add__(self, other):
        if isinstance(other, OperatorBase):
            if self.shape != other.shape:
                raise ValueError(f"Operator + Operator: shape mismatch {self.shape} vs {other.shape}.")
            return OperatorBase(self.data + other.data, dtype=self.dtype, sparse=self.sparse or other.sparse)
        other = np.asarray(other, dtype=self.dtype)
        if other.ndim == 2 and other.shape == self.shape:
            return OperatorBase(self.data + other, dtype=self.dtype, sparse=self.sparse)
        raise TypeError(f"Unsupported operand type for +: {type(other)}")

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, OperatorBase):
            if self.shape != other.shape:
                raise ValueError(f"Operator - Operator: shape mismatch {self.shape} vs {other.shape}.")
            return OperatorBase(self.data - other.data, dtype=self.dtype, sparse=self.sparse or other.sparse)
        other = np.asarray(other, dtype=self.dtype)
        if other.ndim == 2 and other.shape == self.shape:
            return OperatorBase(self.data - other, dtype=self.dtype, sparse=self.sparse)
        raise TypeError(f"Unsupported operand type for -: {type(other)}")

    def __rsub__(self, other):
        other = np.asarray(other, dtype=self.dtype)
        if other.ndim == 2 and other.shape == self.shape:
            return OperatorBase(other - self.data, dtype=self.dtype, sparse=self.sparse)
        raise TypeError(f"Unsupported operand type for -: {type(other)}")

    def __mul__(self, other):
        # scalar scaling only (not matrix multiply; that's @)
        if np.isscalar(other):
            return OperatorBase(self.data * other, dtype=self.dtype, sparse=self.sparse)
        if isinstance(other, OperatorBase):
            if self.shape != other.shape:
                raise ValueError(f"Operator * Operator (elemwise): shape mismatch {self.shape} vs {other.shape}.")
            return OperatorBase(self.data * other.data, dtype=self.dtype, sparse=self.sparse or other.sparse)
        other = np.asarray(other, dtype=self.dtype)
        if other.ndim == 2 and other.shape == self.shape:
            return OperatorBase(self.data * other, dtype=self.dtype, sparse=self.sparse)
        raise TypeError(f"Unsupported operand type for *: {type(other)}")

    def __rmul__(self, other):
        if np.isscalar(other):
            return OperatorBase(other * self.data, dtype=self.dtype, sparse=self.sparse)
        return self.__mul__(other)

    def __truediv__(self, other):
        if np.isscalar(other):
            if other == 0:
                raise ZeroDivisionError("division by zero")
            return OperatorBase(self.data / other, dtype=self.dtype, sparse=self.sparse)
        if isinstance(other, OperatorBase):
            if self.shape != other.shape:
                raise ValueError(f"Operator / Operator (elemwise): shape mismatch {self.shape} vs {other.shape}.")
            return OperatorBase(self.data / other.data, dtype=self.dtype, sparse=self.sparse or other.sparse)
        other = np.asarray(other, dtype=self.dtype)
        if other.ndim == 2 and other.shape == self.shape:
            return OperatorBase(self.data / other, dtype=self.dtype, sparse=self.sparse)
        raise TypeError(f"Unsupported operand type for /: {type(other)}")

    def __rtruediv__(self, other):
        if np.isscalar(other):
            return OperatorBase(other / self.data, dtype=self.dtype, sparse=self.sparse)
        other = np.asarray(other, dtype=self.dtype)
        if other.ndim == 2 and other.shape == self.shape:
            return OperatorBase(other / self.data, dtype=self.dtype, sparse=self.sparse)
        raise TypeError(f"Unsupported operand type for /: {type(other)}")

    def __neg__(self):
        return OperatorBase(-self.data, dtype=self.dtype, sparse=self.sparse)

    def __pos__(self):
        return self

    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"data={self.data}, "
            f"shape={self.shape}, "
            f"dtype={self.dtype}, "
            f"sparse={self.sparse}"
            f")"
        )

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}\n"
            f"data={self.data}, "
            f"  shape : {self.shape}\n"
            f"  dtype : {self.dtype}\n"
            f"  sparse: {self.sparse}"
        )
    
class ConvolutionOperator(OperatorBase):
    def __init__(self,
                 kernel: npt.NDArray[dtype_base] = (-1, 1),
                 offset: np.int32 = None,
                 shape: Tuple[np.int32, np.int32] = (1, 1),
                 dtype: Optional[np.dtype] = dtype_base,
                 sparse=sparse
                 ):
        kernel = np.asarray(kernel, dtype=dtype)
        if kernel.ndim != 1:
            raise ValueError(f"ConvolutionOperator expects a 1D kernel, got ndim={kernel.ndim}, shape={kernel.shape}.")
        if shape[0] != shape[1]:
            raise ValueError(f"Shape must be equal for both dimensions, got {shape}.")

        self.kernel = kernel
        self.offset = (len(self.kernel) // 2) if offset is None else int(offset)
        self.shape = (int(shape[0]), int(shape[1]))

        data = self._from_kernel(self.shape[0], self.offset, self.kernel, dtype, sparse)
        super().__init__(data, dtype=dtype, sparse=sparse)

    @staticmethod
    def _from_kernel(N: int, offset: int, kernel: npt.NDArray[dtype_base], dtype: np.dtype, sparse: bool):
        if offset < 0 or offset >= N:
            raise ValueError(f"offset must satisfy 0 <= offset < N, got offset={offset}, N={N}.")

        first_col = np.zeros(N, dtype=dtype)
        first_row = np.zeros(N, dtype=dtype)

        for k, val in enumerate(kernel):
            d = k - offset
            if d >= 0:
                if d < N:
                    first_col[d] = val
            else:
                idx = -d
                if idx < N:
                    first_row[idx] = val

        first_row[0] = first_col[0]

        A = toeplitz(first_col, first_row)
        return csc_array(A) if sparse else A

class AcousticStationaryOperator(OperatorBase):
    def __init__(self,
                 wavelet: npt.NDArray[dtype_base],
                 nt: np.int32,
                 dtype: Optional[np.dtype] = dtype_base,
                 sparse=sparse
                 ):
        self.wavelet = np.asarray(wavelet, dtype=dtype)
        self.nt = int(nt)
        self.dtype = dtype
        self.sparse = sparse

        # Create the acoustic operator
        wavelet_op = ConvolutionOperator(kernel=self.wavelet, offset=None, shape=(self.nt, self.nt), dtype=dtype, sparse=sparse)
        first_deriv_op = ConvolutionOperator(kernel=np.array([1, -1], dtype=dtype), offset=1, shape=(self.nt, self.nt), dtype=dtype, sparse=sparse)
        # Zero out the last row to handle the boundary condition.
        # If the operator is stored in CSC, structural changes are expensive; do it in LIL and convert back.
        if first_deriv_op.sparse:
            data_lil = first_deriv_op.data.tolil()
            data_lil[-1, :] = 0
            first_deriv_op.data = data_lil.tocsc()
        else:
            first_deriv_op.data[-1, :] = 0

        acoustic_op = 0.5 * (wavelet_op @ first_deriv_op)

        super().__init__(acoustic_op.data if hasattr(acoustic_op, "data") else acoustic_op,
                         dtype=self.dtype,
                         sparse=self.sparse)
        

def effective_angle(theta_min_deg: float, theta_max_deg: float, points: int = 32) -> float:
    """Возвращает эффективный угол в радианах по среднему квадрату синуса."""
    if points < 1:
        raise ValueError("Число точек должно быть положительным.")
    angles = np.linspace(DTYPE_BASE(theta_min_deg), DTYPE_BASE(theta_max_deg), points, dtype=DTYPE_BASE)
    return float(np.arcsin(np.sqrt(np.mean(np.sin(np.deg2rad(angles)) ** 2))))


def aki_richards_coefficients(theta: float, vs_vp: float | np.ndarray) -> np.ndarray:
    """Коэффициенты при разностях lnVp, lnVs и lnRho для угла в радианах."""
    angle = DTYPE_BASE(theta)
    ratio = np.asarray(vs_vp, dtype=DTYPE_BASE)
    shear = -DTYPE_BASE(4) * np.square(ratio) * np.square(np.sin(angle))
    half = DTYPE_BASE(0.5)
    vp = np.full_like(ratio, half * (1 + np.square(np.tan(angle))))
    return np.stack((vp, shear, half * (DTYPE_BASE(1) + shear)), axis=-1)


class ElasticStationaryOperator(OperatorBase):
    def __init__(self, wavelets: np.ndarray, nt: int, m: int, dtype: np.dtype = DTYPE_BASE,
                 sparse: bool = SPARSE, *, coefficients: np.ndarray | None = None) -> None:
        self.n_stacks = int(m)  # number of seismic items (partial angle stacks)
        if self.n_stacks <= 0:
            raise ValueError(f"m must be positive, got m={m}.")

        self.nt = int(nt)
        if self.nt <= 0:
            raise ValueError(f"nt must be positive, got nt={nt}.")

        if coefficients is not None and np.dtype(dtype) != np.dtype(DTYPE_BASE):
            raise ValueError("Для коэффициентов Аки — Ричардса требуется тип float32.")
        self.dtype = dtype
        self.sparse = sparse

        wavelets_arr = np.asarray(wavelets, dtype=dtype)
        if wavelets_arr.ndim == 1:
            wavelets_arr = np.broadcast_to(wavelets_arr, (self.n_stacks, wavelets_arr.shape[0]))
        elif wavelets_arr.ndim == 2:
            if wavelets_arr.shape[0] != self.n_stacks:
                raise ValueError(
                    f"wavelets must contain 1 or m items; got shape={wavelets_arr.shape}, m={self.n_stacks}."
                )
        else:
            raise ValueError(f"wavelets must be 1D or 2D, got ndim={wavelets_arr.ndim}, shape={wavelets_arr.shape}.")

        self.wavelets = wavelets_arr

        # Shared first-derivative operator (boundary condition: last row zeros).
        first_deriv_op = ConvolutionOperator(
            kernel=np.array([1, -1], dtype=dtype),
            offset=1,
            shape=(self.nt, self.nt),
            dtype=dtype,
            sparse=sparse,
        )
        if first_deriv_op.sparse:
            data_lil = first_deriv_op.data.tolil()
            data_lil[-1, :] = 0
            first_deriv_op.data = data_lil.tocsc()
        else:
            first_deriv_op.data[-1, :] = 0

        D = first_deriv_op.data

        if coefficients is not None:
            coefficients = np.asarray(coefficients, dtype=DTYPE_BASE)
            shape = (self.n_stacks, self.nt, 3)
            if coefficients.shape == (self.n_stacks, 3):
                coefficients = np.broadcast_to(coefficients[:, None, :], shape)
            elif coefficients.shape != shape:
                raise ValueError(f"Ожидается форма коэффициентов ({self.n_stacks}, 3) или {shape}.")
            identity = np.eye(3, dtype=DTYPE_BASE)
            D = kron(D, identity, format="csr") if sparse else np.kron(D, identity)
            columns = np.arange(3 * self.nt)
            rows = columns // 3

        blocks = []
        for i, wavelet in enumerate(self.wavelets):
            W = ConvolutionOperator(wavelet, shape=(self.nt, self.nt), dtype=dtype, sparse=sparse).data
            if coefficients is None:
                blocks.append(0.5 * (W @ D))
            else:
                mixing = csc_array((coefficients[i].ravel(), (rows, columns)), shape=(self.nt, 3 * self.nt))
                if not sparse:
                    mixing = mixing.toarray()
                blocks.append(W @ (mixing @ D))
        data = vstack(blocks, format="csc") if sparse else np.vstack(blocks)

        super().__init__(data, dtype=self.dtype, sparse=self.sparse)
        
        
        
