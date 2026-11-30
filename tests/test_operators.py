import unittest

import numpy as np

from sinterpy.constants import DTYPE_BASE
from sinterpy.operators import AcousticStationaryOperator, ConvolutionOperator, OperatorBase
from sinterpy.operators import ElasticStationaryOperator, aki_richards_coefficients, effective_angle
from sinterpy.utils import ricker_wavelet


class TestOperators(unittest.TestCase):
    def test_operator_base_matvec_and_rmatvec(self) -> None:
        A = np.array([[1.0, 2.0], [3.0, 4.0], [-1.0, 0.0]], dtype=DTYPE_BASE)
        op = OperatorBase(A, dtype=DTYPE_BASE, sparse=False)

        x = np.array([0.5, -2.0], dtype=DTYPE_BASE)
        y = op.matvec(x)
        self.assertTrue(np.allclose(y, A @ x))

        z = np.array([1.0, 2.0, 3.0], dtype=DTYPE_BASE)
        w = op.rmatvec(z)
        self.assertTrue(np.allclose(w, A.T @ z))

        with self.assertRaises(ValueError):
            _ = op.matvec(np.zeros(3, dtype=DTYPE_BASE))
        with self.assertRaises(ValueError):
            _ = op.rmatvec(np.zeros(2, dtype=DTYPE_BASE))

    def test_operator_operator_matmul(self) -> None:
        A = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=DTYPE_BASE)
        B = np.array([[2.0, 0.0], [1.0, -1.0]], dtype=DTYPE_BASE)

        opA = OperatorBase(A, dtype=DTYPE_BASE, sparse=False)
        opB = OperatorBase(B, dtype=DTYPE_BASE, sparse=False)

        opC = opA @ opB
        C = opC.to_numpy()
        self.assertTrue(np.allclose(C, A @ B))

    def test_convolution_operator_matches_expected_matrix(self) -> None:
        n = 4
        op = ConvolutionOperator(
            kernel=np.array([1.0, -1.0], dtype=DTYPE_BASE),
            offset=np.int32(1),
            shape=(np.int32(n), np.int32(n)),
            dtype=DTYPE_BASE,
            sparse=False,
        )

        expected = np.array(
            [
                [-1.0, 1.0, 0.0, 0.0],
                [0.0, -1.0, 1.0, 0.0],
                [0.0, 0.0, -1.0, 1.0],
                [0.0, 0.0, 0.0, -1.0],
            ],
            dtype=DTYPE_BASE,
        )
        self.assertTrue(np.array_equal(op.to_numpy(), expected))

        x = np.array([1.0, 2.0, 3.0, 4.0], dtype=DTYPE_BASE)
        y = op @ x
        self.assertTrue(np.allclose(y, np.array([1.0, 1.0, 1.0, -4.0], dtype=DTYPE_BASE)))

        with self.assertRaises(ValueError):
            _ = ConvolutionOperator(
                kernel=np.array([1.0, -1.0], dtype=DTYPE_BASE),
                offset=np.int32(n),
                shape=(np.int32(n), np.int32(n)),
                dtype=DTYPE_BASE,
                sparse=False,
            )

    def test_acoustic_stationary_operator_constant_model_zero(self) -> None:
        nt = np.int32(16)
        wavelet = ricker_wavelet(
            f_hz=DTYPE_BASE(25.0),
            dt=DTYPE_BASE(0.002),
            nt=np.int32(9),
        ).astype(DTYPE_BASE)

        A = AcousticStationaryOperator(wavelet=wavelet, nt=nt, dtype=DTYPE_BASE, sparse=False)
        x = np.full(int(nt), 2.0, dtype=DTYPE_BASE)
        y = A @ x

        self.assertEqual(y.dtype, DTYPE_BASE)
        self.assertTrue(np.allclose(y, 0.0, rtol=0.0, atol=1e-6))

    def test_zero_angle_acoustic_equivalence(self) -> None:
        nt = 12
        rng = np.random.default_rng(42)
        x = rng.standard_normal(nt, dtype=DTYPE_BASE)
        model = np.zeros((nt, 3), dtype=DTYPE_BASE)
        model[:, 1] = rng.standard_normal(nt, dtype=DTYPE_BASE)
        wavelet = np.array([1, 2, -1], dtype=DTYPE_BASE)
        expected = AcousticStationaryOperator(wavelet, nt) @ x
        coefficients = aki_richards_coefficients(0.0, 0.5)[None, :]
        op = ElasticStationaryOperator(wavelet, nt, 1, coefficients=coefficients)
        for fraction in (1, 0.5):
            model[:, 0] = fraction * x
            model[:, 2] = (1 - fraction) * x
            np.testing.assert_allclose(op @ model.ravel(), expected, rtol=1e-5)

    def test_elastic_sparse_dense(self) -> None:
        nt = 8
        wavelets = np.array([[1, 2, -1], [0, 1, 0], [2, -1, 1]], dtype=DTYPE_BASE)
        ratios = np.linspace(DTYPE_BASE(0.4), DTYPE_BASE(0.6), nt, dtype=DTYPE_BASE)
        coefficients = np.stack([aki_richards_coefficients(t, ratios) for t in (0, 0.2, 0.5)])
        self.assertEqual(coefficients.dtype, DTYPE_BASE)
        model = np.random.default_rng(17).standard_normal((nt, 3), dtype=DTYPE_BASE)
        differences = np.diff(model, axis=0, append=model[-1:])
        expected = np.concatenate([
            np.convolve(np.sum(c * differences, axis=1), w, mode="same")
            for c, w in zip(coefficients, wavelets)
        ])
        dense = ElasticStationaryOperator(wavelets, nt, 3, sparse=False, coefficients=coefficients)
        sparse = ElasticStationaryOperator(wavelets, nt, 3, sparse=True, coefficients=coefficients)
        for op in (dense, sparse):
            self.assertEqual(op.shape, (3 * nt, 3 * nt))
            self.assertEqual(op.dtype, DTYPE_BASE)
            np.testing.assert_allclose(op @ model.ravel(), expected, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(dense.to_numpy(), sparse.to_numpy(), atol=1e-6)

    def test_elastic_coefficients_shape(self) -> None:
        wavelet = np.ones(1, dtype=DTYPE_BASE)
        for shape in ((3,), (1, 3), (2, 1, 3), (2, 8, 2)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                ElasticStationaryOperator(wavelet, 8, 2, coefficients=np.zeros(shape, dtype=DTYPE_BASE))

    def test_effective_angle(self) -> None:
        self.assertEqual(effective_angle(0, 0), 0)
        self.assertAlmostEqual(effective_angle(10, 10), np.deg2rad(DTYPE_BASE(10)))

