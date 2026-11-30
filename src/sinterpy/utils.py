"""Small DSP utilities."""

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, filtfilt

from .constants import ArrayF32, DTYPE_BASE

dtype_base = DTYPE_BASE

__all__ = [
    "ricker_wavelet",
    "butter_lowpass_filter",
    "build_structure_tensor_cuboid",
    "smooth_structure_tensor_cuboid",
    "structure_tensor_eigvals",
    "structure_tensor_tv_2traces",
]

def ricker_wavelet(f_hz: DTYPE_BASE, dt: DTYPE_BASE, nt: np.int32) -> ArrayF32:
    t0 = (nt - 1) / 2 * dt
    t = np.arange(nt) * dt - t0
    a = (np.pi * f_hz * t) ** 2
    return (1 - 2 * a) * np.exp(-a)

def butter_lowpass_filter(data, cutoff, fs, order):
    """
    Lowpass filter
    fs - sample rate, Hz
    cutoff - desired cutoff frequency, Hz
    order - sin wave can be approx represented as quadratic
    """
    normal_cutoff = 2*cutoff / fs
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y


def build_structure_tensor_cuboid(
    dx: npt.ArrayLike,
    dy: npt.ArrayLike,
) -> npt.NDArray[dtype_base]:
    """
    Build a per-sample 2x2 structure-tensor cuboid.

    The returned array has shape ``(2, 2, n)``:
        [[dx*dx, dx*dy],
         [dx*dy, dy*dy]]
    """
    dx = np.asarray(dx, dtype=dtype_base).ravel()
    dy = np.asarray(dy, dtype=dtype_base).ravel()
    if dx.size == 0 or dy.size == 0:
        raise ValueError("dx and dy must be non-empty vectors.")
    if dx.shape != dy.shape:
        raise ValueError(f"dx and dy must have the same shape, got {dx.shape} and {dy.shape}.")

    out = np.empty((2, 2, dx.size), dtype=dtype_base)
    out[0, 0, :] = dx * dx
    out[0, 1, :] = dx * dy
    out[1, 0, :] = out[0, 1, :]
    out[1, 1, :] = dy * dy
    return out


def smooth_structure_tensor_cuboid(
    cuboid: npt.ArrayLike,
    sigma: dtype_base = 1.0,
) -> npt.NDArray[dtype_base]:
    """
    Smooth structure-tensor components along the sample axis.

    ``cuboid`` must have shape ``(2, 2, n)``. Smoothing is applied only along
    axis 2, so tensor components are not mixed with each other.
    """
    arr = np.asarray(cuboid, dtype=dtype_base)
    if arr.ndim != 3 or arr.shape[:2] != (2, 2):
        raise ValueError(f"cuboid must have shape (2, 2, n), got {arr.shape}.")
    if sigma is None or float(sigma) <= 0.0:
        return arr.copy()
    return gaussian_filter(arr, sigma=(0.0, 0.0, float(sigma))).astype(dtype_base)


def structure_tensor_eigvals(cuboid: npt.ArrayLike) -> npt.NDArray[dtype_base]:
    """
    Compute eigenvalues for a stack of 2x2 structure tensors.

    Returns an array of shape ``(n, 2)`` where column 0 is the larger eigenvalue
    and column 1 is the smaller eigenvalue.
    """
    arr = np.asarray(cuboid, dtype=dtype_base)
    if arr.ndim != 3 or arr.shape[:2] != (2, 2):
        raise ValueError(f"cuboid must have shape (2, 2, n), got {arr.shape}.")

    a = arr[0, 0, :]
    b = arr[0, 1, :]
    c = arr[1, 1, :]
    delta = np.sqrt((a - c) * (a - c) + dtype_base(4.0) * b * b)
    eig1 = dtype_base(0.5) * (a + c + delta)
    eig2 = dtype_base(0.5) * (a + c - delta)
    return np.vstack((eig1, eig2)).T.astype(dtype_base)


def structure_tensor_tv_2traces(
    x: npt.ArrayLike,
    x_neighbor: npt.ArrayLike,
    deriv_op,
    sigma: dtype_base = 1.0,
    eps: dtype_base = 1e-8,
    delta: dtype_base = 1e-12,
) -> tuple[dtype_base, npt.NDArray[dtype_base]]:
    """
    Structure-tensor TV for a two-trace image, with gradient w.r.t. ``x``.

    Horizontal gradient is ``x - x_neighbor``. Vertical gradient is ``D @ x``.
    If ``D @ x`` has fewer samples than ``x``, the horizontal gradient is
        truncated to the same length before building the tensor.
    """
    x = np.asarray(x, dtype=dtype_base).ravel()
    x_neighbor = np.asarray(x_neighbor, dtype=dtype_base).ravel()
    if x.size == 0 or x_neighbor.size == 0:
        raise ValueError("x and x_neighbor must be non-empty vectors.")
    if x.shape != x_neighbor.shape:
        raise ValueError(
            f"x and x_neighbor must have the same shape, got {x.shape} and {x_neighbor.shape}."
        )

    grad_y = np.asarray(deriv_op @ x, dtype=dtype_base).ravel()
    n_tensor = int(grad_y.size)
    if n_tensor > x.size:
        raise ValueError(f"D @ x has length {n_tensor}, which exceeds x length {x.size}.")

    grad_x_full = x - x_neighbor
    grad_x = grad_x_full[:n_tensor]
    grad_y = grad_y[:n_tensor]

    tensor = build_structure_tensor_cuboid(grad_x, grad_y)
    tensor_sm = smooth_structure_tensor_cuboid(tensor, sigma=sigma)

    t11 = tensor_sm[0, 0, :]
    t22 = tensor_sm[1, 1, :]
    t12 = tensor_sm[0, 1, :]

    inner = np.maximum(t11 * t22 - t12 * t12, dtype_base(0.0))
    g_det = np.sqrt(inner + dtype_base(delta))
    f_arg = t11 + t22 + dtype_base(2.0) * g_det + dtype_base(eps)
    f = np.sqrt(np.maximum(f_arg, dtype_base(eps)))
    cost = dtype_base(np.sum(f))

    df_dt11_sm = dtype_base(0.5) / f * (dtype_base(1.0) + t22 / g_det)
    df_dt22_sm = dtype_base(0.5) / f * (dtype_base(1.0) + t11 / g_det)
    df_dt12_sm = -t12 / (f * g_det)

    adj = np.empty_like(tensor_sm, dtype=dtype_base)
    adj[0, 0, :] = df_dt11_sm
    adj[0, 1, :] = df_dt12_sm
    adj[1, 0, :] = dtype_base(0.0)
    adj[1, 1, :] = df_dt22_sm
    adj_raw = smooth_structure_tensor_cuboid(adj, sigma=sigma)

    df_dt11 = adj_raw[0, 0, :]
    df_dt22 = adj_raw[1, 1, :]
    df_dt12 = adj_raw[0, 1, :]

    df_dgrad_x = dtype_base(2.0) * df_dt11 * grad_x + df_dt12 * grad_y
    df_dgrad_y = dtype_base(2.0) * df_dt22 * grad_y + df_dt12 * grad_x

    grad = np.zeros_like(x, dtype=dtype_base)
    grad[:n_tensor] += df_dgrad_x
    grad += np.asarray(deriv_op.T @ df_dgrad_y, dtype=dtype_base).ravel()
    return cost, np.asarray(grad, dtype=dtype_base)
