from __future__ import annotations

"""Objective functions."""

from . import losses
import numpy as np
import numpy.typing as npt
from abc import ABC, abstractmethod

from .constants import ArrayF32, DTYPE_BASE, SPARSE
from .operators import ConvolutionOperator
from .utils import structure_tensor_tv_2traces

__all__ = [
    "CompositeObjective",
    "ModelBasedObjective",
    "SparseSpikeObjective",
    "StructureTensorTVObjective",
    "ObjectiveBase",
]

array_like = ArrayF32
dtype_base = DTYPE_BASE
Loss = losses.LossFunctionBase


class ObjectiveBase(ABC):
    def __add__(self, other):
        if other == 0:
            return self
        if not isinstance(other, ObjectiveBase):
            return NotImplemented
        return CompositeObjective(self, other)

    def __radd__(self, other):
        if other == 0:
            return self
        if not isinstance(other, ObjectiveBase):
            return NotImplemented
        return CompositeObjective(other, self)

    @abstractmethod
    def __call__(self, x: ArrayF32) -> dtype_base:
        ...

    @abstractmethod
    def gradient(self, x: ArrayF32) -> ArrayF32:
        ...


class CompositeObjective(ObjectiveBase):
    def __init__(self, *objectives: ObjectiveBase):
        self.objectives: list[ObjectiveBase] = []
        for obj in objectives:
            if isinstance(obj, CompositeObjective):
                self.objectives.extend(obj.objectives)
            elif isinstance(obj, ObjectiveBase):
                self.objectives.append(obj)
            else:
                raise TypeError(f"Expected ObjectiveBase, got {type(obj)}.")
        if not self.objectives:
            raise ValueError("CompositeObjective requires at least one objective.")

    def __call__(self, x: npt.NDArray) -> dtype_base:
        f = dtype_base(0.0)
        for obj in self.objectives:
            f = dtype_base(f + obj(x))
        return dtype_base(f)

    def gradient(self, x: npt.NDArray) -> npt.NDArray:
        gradients = [np.asarray(obj.gradient(x), dtype=dtype_base).ravel() for obj in self.objectives]
        g = gradients[0].copy()
        for other in gradients[1:]:
            if other.shape != g.shape:
                raise ValueError(f"Gradient shape mismatch: {g.shape} vs {other.shape}.")
            g += other
        return np.asarray(g, dtype=dtype_base)



class ModelBasedObjective(ObjectiveBase):

    def __init__(
        self,
        predict,                 # callable: x -> y_pred
        predict_grad,            # callable: x -> J (or applies J^T to a vector)
        real: array_like,        # observed y
        prior: array_like,       # x0 (prior model vector)
        misfit_loss: Loss,       # data misfit loss
        mbi_loss: Loss = None,   # prior/regularization loss
        lam: dtype_base = 0.0,   # prior weight
    ):
        self.predict = predict
        self.predict_grad = predict_grad
        self.real = np.asarray(real, dtype=dtype_base).ravel()
        self.prior = np.asarray(prior, dtype=dtype_base).ravel()
        self.misfit_loss = misfit_loss
        self.mbi_loss = mbi_loss
        self.lam = lam

    def _as_x(self, x: npt.NDArray) -> npt.NDArray:
        return np.asarray(x, dtype=dtype_base).ravel()

    def __call__(self, x: npt.NDArray) -> dtype_base:
        x = self._as_x(x)

        r_data = self.predict(x) - self.real
        f = self.misfit_loss.value(r_data)

        if self.mbi_loss and self.lam != 0.0:
            r_prior = x - self.prior
            f = dtype_base(f + self.lam * self.mbi_loss.value(r_prior))

        return dtype_base(f)

    def gradient(self, x: npt.NDArray) -> npt.NDArray:
        x = self._as_x(x)

        r_data = self.predict(x) - self.real
        g_r = self.misfit_loss.grad_r(r_data)

        J = self.predict_grad(x)          # expected shape (m, n)
        g = J.T @ g_r                     # shape (n,)

        if self.mbi_loss and self.lam != 0.0:
            r_prior = x - self.prior
            g += self.lam * self.mbi_loss.grad_r(r_prior)

        return np.asarray(g, dtype=dtype_base)


class SparseSpikeObjective(ObjectiveBase):
    """
    Sparse-spike penalty on reflection coefficients: D * lnX.

    The L1 term uses a (smooth) L1 loss to keep the objective differentiable.
    """

    def __init__(
        self,
        prior: array_like,       # x0 (prior model vector, used for size)
        deriv_op=None,
        ssi_loss: Loss = None,   # sparse-spike (L1) loss on D @ x
        ssi_lam: dtype_base = 0.0,  # sparse-spike weight
    ):
        self.prior = np.asarray(prior, dtype=dtype_base).ravel()
        n = int(np.asarray(prior, dtype=dtype_base).size)
        self.deriv_op = deriv_op if deriv_op is not None else ConvolutionOperator(
            kernel=np.array([1, -1], dtype=dtype_base),
            offset=1,
            shape=(n, n),
            dtype=dtype_base,
            sparse=SPARSE,
        )
        self.ssi_loss = ssi_loss if ssi_loss is not None else losses.L1Loss()
        self.ssi_lam = dtype_base(ssi_lam)

    def _as_x(self, x: npt.NDArray) -> npt.NDArray:
        x = np.asarray(x, dtype=dtype_base).ravel()
        if x.shape != self.prior.shape:
            raise ValueError(f"x must have shape {self.prior.shape}, got {x.shape}.")
        return x

    def __call__(self, x: npt.NDArray) -> dtype_base:
        x = self._as_x(x)
        f = dtype_base(0.0)

        if self.ssi_lam != 0.0:
            r_refl = self.deriv_op @ x
            f = dtype_base(f + self.ssi_lam * self.ssi_loss.value(r_refl))

        return dtype_base(f)

    def gradient(self, x: npt.NDArray) -> npt.NDArray:
        x = self._as_x(x)
        g = np.zeros_like(x, dtype=dtype_base)

        if self.ssi_lam != 0.0:
            r_refl = self.deriv_op @ x
            g_refl = self.ssi_loss.grad_r(r_refl)
            g = g + self.ssi_lam * (self.deriv_op.T @ g_refl)

        return np.asarray(g, dtype=dtype_base)


class StructureTensorTVObjective(ObjectiveBase):
    """
    Structure-tensor TV penalty for one trace and one neighbor trace.

    This objective returns only the STV term. Add it to ``ModelBasedObjective``
    or other objectives to compose combined inversion criteria.
    """

    def __init__(
        self,
        prior: array_like,
        neighbor: array_like,
        deriv_op=None,
        stv_lam: dtype_base = 0.0,
        stv_sigma: dtype_base = 1.0,
        stv_eps: dtype_base = 1e-8,
        stv_delta: dtype_base = 1e-12,
    ):
        self.prior = np.asarray(prior, dtype=dtype_base).ravel()
        self.neighbor = np.asarray(neighbor, dtype=dtype_base).ravel()
        if self.neighbor.shape != self.prior.shape:
            raise ValueError(
                f"neighbor must have same shape as prior, got {self.neighbor.shape} and {self.prior.shape}."
            )

        n = int(self.prior.size)
        self.deriv_op = deriv_op if deriv_op is not None else ConvolutionOperator(
            kernel=np.array([1, -1], dtype=dtype_base),
            offset=1,
            shape=(n, n),
            dtype=dtype_base,
            sparse=SPARSE,
        )
        self.stv_lam = dtype_base(stv_lam)
        self.stv_sigma = dtype_base(stv_sigma)
        self.stv_eps = dtype_base(stv_eps)
        self.stv_delta = dtype_base(stv_delta)

    def _as_x(self, x: npt.NDArray) -> npt.NDArray:
        x = np.asarray(x, dtype=dtype_base).ravel()
        if x.shape != self.prior.shape:
            raise ValueError(f"x must have shape {self.prior.shape}, got {x.shape}.")
        return x

    def __call__(self, x: npt.NDArray) -> dtype_base:
        x = self._as_x(x)
        f = dtype_base(0.0)

        if self.stv_lam != 0.0:
            cost, _ = structure_tensor_tv_2traces(
                x,
                self.neighbor,
                self.deriv_op,
                sigma=self.stv_sigma,
                eps=self.stv_eps,
                delta=self.stv_delta,
            )
            f = dtype_base(f + self.stv_lam * cost)

        return dtype_base(f)

    def gradient(self, x: npt.NDArray) -> npt.NDArray:
        x = self._as_x(x)
        g = np.zeros_like(x, dtype=dtype_base)

        if self.stv_lam != 0.0:
            _, stv_grad = structure_tensor_tv_2traces(
                x,
                self.neighbor,
                self.deriv_op,
                sigma=self.stv_sigma,
                eps=self.stv_eps,
                delta=self.stv_delta,
            )
            g = g + self.stv_lam * stv_grad

        return np.asarray(g, dtype=dtype_base)
