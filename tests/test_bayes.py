"""Проверки байесовской инверсии по аналитическим и плотным матричным формулам."""
from __future__ import annotations

from functools import partial
import unittest
from unittest.mock import patch

import numpy as np

from sinterpy.bayes import GaussianPosterior, GaussianPosteriorFamily, GaussianPriorObjective, exp_precision
from sinterpy.constants import DTYPE_BASE, ArrayF32
from sinterpy.losses import L2Loss
from sinterpy.objective import ModelBasedObjective
from sinterpy.operators import AcousticStationaryOperator, OperatorBase
from sinterpy.utils import ricker_wavelet

F = DTYPE_BASE


class BayesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(528)

    def check_close(self, actual: ArrayF32 | DTYPE_BASE, expected: ArrayF32 | DTYPE_BASE,
                    atol: float = 1e-5) -> None:
        self.assertEqual(actual.dtype, F)
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=2e-4)

    def test_precision_sample_major(self) -> None:
        n = 8
        idx = np.arange(n, dtype=F)
        corr = np.exp(-np.abs(idx[:, None] - idx) / F(3))
        cov = np.array([[1, .2, -.3], [.2, .8, .1], [-.3, .1, 1.4]], dtype=F)
        for sigma, block in [(F(.7), np.array([[F(.7) * F(.7)]], dtype=F)), (cov, cov)]:
            with self.subTest(p=len(block)):
                q = exp_precision(n, 1, 3, sigma)
                self.assertEqual(q.data.format, "csc")
                self.assertEqual(q.dtype, F)
                self.check_close(q @ np.kron(corr, block), np.eye(q.n, dtype=F))

    def test_scalar(self) -> None:
        g, prior_std, sigma, mu, d = np.array([1.7, .8, .5, -.2, 1.1], dtype=F)
        g_op = OperatorBase(g.reshape(1, 1))
        q = F(1) / (prior_std * prior_std)
        post = GaussianPosterior(g_op, OperatorBase(q.reshape(1, 1)), sigma)
        h = q + g * g / (sigma * sigma)
        expected = (q * mu + g * d / (sigma * sigma)) / h
        mean = post.mean(d.reshape(1), mu.reshape(1))
        std = np.sqrt(F(1) / h)
        self.check_close(mean, expected.reshape(1))
        self.check_close(post.std(), std.reshape(1))
        self.assertEqual(post.factor.dtype, F)
        self.assertEqual(post.bandwidth, 0)
        for quantile, z in zip(post.quantiles(mean), [-1.2816, 0, 1.2816]):
            self.check_close(quantile, np.exp(expected + F(z) * std).reshape(1))

    def test_acoustic_dense_and_batch(self) -> None:
        n = 120
        # В функции Рикера задаём тип временной сетки (nt,) до умножения на dt.
        with patch("sinterpy.utils.np.arange", partial(np.arange, dtype=F)):
            wavelet = ricker_wavelet(F(35), F(.004), 21)
        self.assertEqual(wavelet.dtype, F)
        g = AcousticStationaryOperator(wavelet, n)
        q = exp_precision(n, .004, .025, .6)
        sigma = F(.35)
        s2 = sigma * sigma
        post = GaussianPosterior(g, q, sigma)
        d, mu = self.rng.standard_normal((2, n, 3), dtype=F)
        dense = g.to_numpy()
        cm = np.linalg.inv(q.to_numpy())
        cov = np.linalg.inv(dense.T @ dense / s2 + q.to_numpy())
        data_cov = dense @ cm @ dense.T + s2 * np.eye(n, dtype=F)
        means = post.mean(d, mu)
        self.check_close(means, cov @ (dense.T @ d / s2 + q @ mu))
        self.check_close(means, mu + cm @ dense.T @ np.linalg.solve(data_cov, d - dense @ mu))
        self.check_close(post.std(), np.sqrt(cov.diagonal()))
        shared = post.mean(d, mu[:, 0])
        for i in range(3):
            self.check_close(means[:, i], post.mean(d[:, i], mu[:, i]))
            self.check_close(shared[:, i], post.mean(d[:, i], mu[:, 0]))

    def test_family_matches_posterior(self) -> None:
        m, n = 19, 25
        g = OperatorBase(self.rng.standard_normal((m, n), dtype=F) / np.sqrt(F(n)), sparse=False)
        q = exp_precision(n, 1, 3, .8)
        family = GaussianPosteriorFamily(g, q)
        self.assertEqual(family._lam.dtype, F)
        self.assertEqual(family._v.dtype, F)
        d = self.rng.standard_normal((m, 3), dtype=F)
        mu = self.rng.standard_normal((n, 3), dtype=F)
        for sigma in map(F, (.2, .5, 1.2)):
            with self.subTest(sigma=sigma):
                post = GaussianPosterior(g, q, sigma)
                std = family.std(sigma)
                self.check_close(std, post.std())
                for data, prior in ((d[:, 0], mu[:, 0]), (d, mu), (d, mu[:, 0]), (d[:, :0], mu[:, 0])):
                    mean = family.mean(data, prior, sigma)
                    expected = post.mean(data, prior)
                    self.check_close(mean, expected, atol=5e-5)
                    for actual, ref in zip(family.quantiles(mean, std), post.quantiles(expected)):
                        self.check_close(actual, ref, atol=5e-5)

    def test_evidence_rectangular(self) -> None:
        n, m = 40, 26
        dense = self.rng.standard_normal((m, n), dtype=F) / np.sqrt(F(n))
        q = exp_precision(n, 1, 2, .8)
        post = GaussianPosterior(OperatorBase(dense), q, .5)
        d = self.rng.standard_normal(m, dtype=F)
        mu = self.rng.standard_normal(n, dtype=F)
        s = dense @ np.linalg.inv(q.to_numpy()) @ dense.T + F(.25) * np.eye(m, dtype=F)
        r = d - dense @ mu
        expected = F(-.5) * (F(m) * np.log(F(2 * np.pi)) + np.linalg.slogdet(s)[1]
                              + r @ np.linalg.solve(s, r))
        self.check_close(post.log_evidence(d, mu), expected)

    def test_samples(self) -> None:
        n, k = 12, 4000
        g = OperatorBase(np.eye(n, dtype=F))
        q = exp_precision(n, 1, 4, .8)
        post = GaussianPosterior(g, q, .9)
        mean = self.rng.standard_normal(n, dtype=F)
        draws = post.sample(mean, k, self.rng)
        self.assertEqual(draws.dtype, F)
        self.assertEqual(draws.shape, (n, k))
        self.check_close(draws.mean(axis=1), mean, atol=.04)
        centered = draws - draws.mean(axis=1, keepdims=True)
        empirical = centered @ centered.T / F(k - 1)
        cov = np.linalg.inv(q.to_numpy() + g.to_numpy() / (F(.9) * F(.9)))
        self.assertLess(np.max(np.abs(empirical - cov)), F(.1) * cov.diagonal().max())

    def test_objective(self) -> None:
        n = 5
        q = exp_precision(n, 1, 2, .9)
        mu, x = self.rng.standard_normal((2, n), dtype=F)
        prior = GaussianPriorObjective(mu, q)
        gradient = prior.gradient(x)
        self.check_close(prior(x), F(.5) * ((x - mu) @ (q @ (x - mu))))
        step = F(.002)
        numerical = np.empty(n, dtype=F)
        for i, delta in enumerate(step * np.eye(n, dtype=F)):
            numerical[i] = (prior(x + delta) - prior(x - delta)) / (F(2) * step)
        self.check_close(gradient, numerical, atol=.001)
        data = ModelBasedObjective(q.matvec, lambda _: q, mu, mu, L2Loss())
        combined = data + prior
        self.check_close(combined(x), data(x) + prior(x))
        self.check_close(combined.gradient(x), data.gradient(x) + gradient)

    def test_invalid_inputs(self) -> None:
        for args in [(1, 1, 1, 1), (2, 0, 1, 1), (2, 1, -1, 1), (2, 1, 1, -1),
                     (2, 1, 1, np.array([[1, 2], [2, 1]], dtype=F)),
                     (2, 1, 1, np.array([[1, 1], [0, 1]], dtype=F))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                exp_precision(*args)
        g = OperatorBase(np.eye(3, dtype=F))
        with self.assertRaises(ValueError):
            GaussianPosterior(g, g, 0)
        post = GaussianPosterior(g, g, 1)
        with self.assertRaises(ValueError):
            post.mean(np.ones((3, 2), dtype=F), np.ones((3, 1), dtype=F))
