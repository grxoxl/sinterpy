import unittest

import numpy as np

from sinterpy.constants import DTYPE_BASE
from sinterpy.losses import L2Loss
from sinterpy.objective import (
    CompositeObjective,
    ModelBasedObjective,
    SparseSpikeObjective,
    StructureTensorTVObjective,
)
from sinterpy.utils import (
    build_structure_tensor_cuboid,
    structure_tensor_eigvals,
    structure_tensor_tv_2traces,
)


class TestObjective(unittest.TestCase):
    def test_model_based_objective_matches_manual(self) -> None:
        A = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=DTYPE_BASE)
        b = np.array([1.0, -1.0], dtype=DTYPE_BASE)
        x0 = np.array([0.25, -0.5], dtype=DTYPE_BASE)
        lam = DTYPE_BASE(0.5)

        def predict(x: np.ndarray) -> np.ndarray:
            return (A @ np.asarray(x, dtype=DTYPE_BASE).ravel()).astype(DTYPE_BASE)

        def predict_grad(x: np.ndarray):
            return A

        obj = ModelBasedObjective(
            predict=predict,
            predict_grad=predict_grad,
            real=b,
            prior=x0,
            misfit_loss=L2Loss(),
            mbi_loss=L2Loss(),
            lam=lam,
        )

        x = np.array([0.5, -0.25], dtype=DTYPE_BASE)
        r = (A @ x - b).astype(DTYPE_BASE)
        r_prior = (x - x0).astype(DTYPE_BASE)

        expected_f = 0.5 * float(np.dot(r, r)) + float(lam) * 0.5 * float(np.dot(r_prior, r_prior))
        self.assertAlmostEqual(float(obj(x)), expected_f, places=6)

        expected_g = (A.T @ r + lam * r_prior).astype(DTYPE_BASE)
        g = obj.gradient(x)
        self.assertEqual(g.dtype, DTYPE_BASE)
        self.assertTrue(np.allclose(g, expected_g, rtol=1e-6, atol=1e-6))

        # Finite-difference gradient sanity check (single component).
        idx = 1
        eps = DTYPE_BASE(1e-4)
        e = np.zeros_like(x, dtype=DTYPE_BASE)
        e[idx] = DTYPE_BASE(1.0)
        fp = float(obj((x + eps * e).astype(DTYPE_BASE)))
        fm = float(obj((x - eps * e).astype(DTYPE_BASE)))
        fd = (fp - fm) / float(2.0 * eps)
        self.assertAlmostEqual(float(g[idx]), fd, delta=1e-2)

    def test_sparse_spike_objective_l2_penalty(self) -> None:
        rng = np.random.default_rng(1)
        n = 8
        x = rng.normal(size=n).astype(DTYPE_BASE)
        zeros = np.zeros(n, dtype=DTYPE_BASE)

        obj = SparseSpikeObjective(
            prior=zeros,
            ssi_loss=L2Loss(),
            ssi_lam=DTYPE_BASE(0.1),
        )

        Dx = obj.deriv_op @ x
        expected_f = float(obj.ssi_lam) * 0.5 * float(np.dot(Dx, Dx))
        self.assertAlmostEqual(float(obj(x)), expected_f, places=6)

        expected_g = (obj.ssi_lam * (obj.deriv_op.T @ Dx)).astype(DTYPE_BASE)
        g = obj.gradient(x)
        self.assertEqual(g.dtype, DTYPE_BASE)
        self.assertTrue(np.allclose(g, expected_g, rtol=1e-6, atol=1e-6))

        # Finite-difference gradient sanity check (single component).
        idx = 2
        eps = DTYPE_BASE(1e-4)
        e = np.zeros_like(x, dtype=DTYPE_BASE)
        e[idx] = DTYPE_BASE(1.0)
        fp = float(obj((x + eps * e).astype(DTYPE_BASE)))
        fm = float(obj((x - eps * e).astype(DTYPE_BASE)))
        fd = (fp - fm) / float(2.0 * eps)
        self.assertAlmostEqual(float(g[idx]), fd, delta=1e-2)

    def test_structure_tensor_eigvals_vectorized(self) -> None:
        dx = np.array([1.0, 2.0, 0.5], dtype=DTYPE_BASE)
        dy = np.array([0.0, 1.0, -0.5], dtype=DTYPE_BASE)

        tensor = build_structure_tensor_cuboid(dx, dy)
        eigs = structure_tensor_eigvals(tensor)

        self.assertEqual(tensor.shape, (2, 2, 3))
        self.assertEqual(eigs.shape, (3, 2))
        for i in range(dx.size):
            expected = np.linalg.eigvalsh(tensor[:, :, i].astype(np.float64))[::-1]
            self.assertTrue(np.allclose(eigs[i], expected, rtol=1e-6, atol=1e-6))

    def test_structure_tensor_tv_gradient_matches_finite_difference(self) -> None:
        rng = np.random.default_rng(3)
        n = 6
        x = rng.normal(size=n).astype(DTYPE_BASE)
        x_neighbor = rng.normal(size=n).astype(DTYPE_BASE)
        D = np.eye(n, dtype=DTYPE_BASE) - np.eye(n, k=1, dtype=DTYPE_BASE)

        _, grad = structure_tensor_tv_2traces(
            x,
            x_neighbor,
            D,
            sigma=DTYPE_BASE(0.0),
            eps=DTYPE_BASE(1e-5),
            delta=DTYPE_BASE(1e-5),
        )

        idx = 2
        eps_fd = DTYPE_BASE(1e-2)
        e = np.zeros_like(x)
        e[idx] = DTYPE_BASE(1.0)
        fp, _ = structure_tensor_tv_2traces(
            (x + eps_fd * e).astype(DTYPE_BASE),
            x_neighbor,
            D,
            sigma=DTYPE_BASE(0.0),
            eps=DTYPE_BASE(1e-5),
            delta=DTYPE_BASE(1e-5),
        )
        fm, _ = structure_tensor_tv_2traces(
            (x - eps_fd * e).astype(DTYPE_BASE),
            x_neighbor,
            D,
            sigma=DTYPE_BASE(0.0),
            eps=DTYPE_BASE(1e-5),
            delta=DTYPE_BASE(1e-5),
        )
        fd = (float(fp) - float(fm)) / float(2.0 * eps_fd)

        self.assertEqual(grad.dtype, DTYPE_BASE)
        self.assertAlmostEqual(float(grad[idx]), fd, delta=5e-2)

    def test_objectives_add_to_combine_terms(self) -> None:
        rng = np.random.default_rng(4)
        n = 6
        A = rng.normal(size=(n, n)).astype(DTYPE_BASE)
        b = rng.normal(size=n).astype(DTYPE_BASE)
        prior = rng.normal(size=n).astype(DTYPE_BASE)
        neighbor = rng.normal(size=n).astype(DTYPE_BASE)
        D = np.eye(n, dtype=DTYPE_BASE) - np.eye(n, k=1, dtype=DTYPE_BASE)

        def predict(x: np.ndarray) -> np.ndarray:
            return (A @ np.asarray(x, dtype=DTYPE_BASE).ravel()).astype(DTYPE_BASE)

        def predict_grad(x: np.ndarray):
            return A

        data_obj = ModelBasedObjective(
            predict=predict,
            predict_grad=predict_grad,
            real=b,
            prior=prior,
            misfit_loss=L2Loss(),
            mbi_loss=L2Loss(),
            lam=DTYPE_BASE(0.1),
        )
        ssi_obj = SparseSpikeObjective(
            prior=prior,
            deriv_op=D,
            ssi_loss=L2Loss(),
            ssi_lam=DTYPE_BASE(0.03),
        )
        stv_obj = StructureTensorTVObjective(
            prior=prior,
            neighbor=neighbor,
            deriv_op=D,
            stv_lam=DTYPE_BASE(0.02),
            stv_sigma=DTYPE_BASE(0.0),
            stv_eps=DTYPE_BASE(1e-5),
            stv_delta=DTYPE_BASE(1e-5),
        )
        obj = data_obj + ssi_obj + stv_obj

        x = rng.normal(size=n).astype(DTYPE_BASE)
        val = obj(x)
        grad = obj.gradient(x)

        self.assertIsInstance(obj, CompositeObjective)
        self.assertEqual(np.asarray(val).dtype, DTYPE_BASE)
        self.assertEqual(grad.dtype, DTYPE_BASE)
        self.assertEqual(grad.shape, x.shape)
        expected_val = float(data_obj(x) + ssi_obj(x) + stv_obj(x))
        expected_grad = data_obj.gradient(x) + ssi_obj.gradient(x) + stv_obj.gradient(x)
        self.assertAlmostEqual(float(val), expected_val, places=5)
        self.assertTrue(np.allclose(grad, expected_grad, rtol=1e-6, atol=1e-6))

        idx = 1
        eps_fd = DTYPE_BASE(1e-3)
        e = np.zeros_like(x)
        e[idx] = DTYPE_BASE(1.0)
        fp = float(obj((x + eps_fd * e).astype(DTYPE_BASE)))
        fm = float(obj((x - eps_fd * e).astype(DTYPE_BASE)))
        fd = (fp - fm) / float(2.0 * eps_fd)
        self.assertAlmostEqual(float(grad[idx]), fd, delta=7e-2)
