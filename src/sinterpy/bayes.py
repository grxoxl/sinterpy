"""Байесовская линейная инверсия с гауссовской моделью и шумом."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, cho_solve_banded, cholesky, cholesky_banded, eigh
from scipy.linalg.lapack import stbtrs
from scipy.sparse import csc_array, diags, kron, tril

from .constants import DTYPE_BASE, ArrayF32
from .objective import ObjectiveBase
from .operators import OperatorBase

__all__ = ["exp_precision", "GaussianPriorObjective", "GaussianPosterior", "GaussianPosteriorFamily"]


def _positive(value: float, name: str) -> DTYPE_BASE:
    value = DTYPE_BASE(value)
    if np.ndim(value) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} должно быть положительным конечным числом.")
    return value


def _array(value: ArrayF32, size: int, name: str, batch: bool = False) -> ArrayF32:
    value = np.asarray(value, dtype=DTYPE_BASE)
    if value.ndim not in ((1, 2) if batch else (1,)) or value.shape[0] != size:
        raise ValueError(f"Неверная форма {name}: {value.shape}, ожидается первая ось {size}.")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} содержит неконечные значения.")
    return value


def exp_precision(n: int, dt: float, corr_len: float, sigma0: float | np.ndarray) -> OperatorBase:
    """Строит матрицу точности (n*p, n*p), группируя p свойств каждого отсчёта."""
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("Число отсчётов n должно быть целым и не меньше двух.")
    lag = _positive(dt, "dt") / _positive(corr_len, "corr_len")
    cov = np.asarray(sigma0, dtype=DTYPE_BASE)
    if cov.ndim == 0:
        std = _positive(cov, "sigma0")
        cov = (std * std).reshape(1, 1)
    if cov.ndim != 2 or not cov.size or not np.array_equal(cov, cov.T):
        raise ValueError("sigma0 должна быть симметричной матрицей ковариации (p, p).")
    try:
        factor = cholesky(cov, lower=True)
        block = cho_solve((factor, True), np.eye(len(cov), dtype=DTYPE_BASE))
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError("sigma0 должна быть конечной положительно определённой матрицей.") from exc
    block = np.tril(block) + np.tril(block, -1).T
    a = np.exp(-lag)
    scale = -np.expm1(-DTYPE_BASE(2) * lag)
    if a == DTYPE_BASE(1) or not np.isfinite(block).all():
        raise ValueError("Параметры априорной модели вне разрешения float32.")
    main = np.ones(n, dtype=DTYPE_BASE)
    main[1:-1] += a * a
    off = np.full(n - 1, -a, dtype=DTYPE_BASE)
    temporal = diags([off / scale, main / scale, off / scale], [-1, 0, 1], dtype=DTYPE_BASE)
    matrix = kron(temporal, block, format="csc")
    if not np.isfinite(matrix.data).all():
        raise ValueError("Элементы матрицы точности выходят за диапазон float32.")
    return OperatorBase(matrix)


def _factor(matrix: csc_array) -> ArrayF32:
    """Упаковывает нижний треугольник и возвращает фактор в ленте (b+1, N)."""
    lower = tril(matrix, format="coo")
    lower.eliminate_zeros()
    offsets = lower.row - lower.col
    band = np.zeros((int(offsets.max(initial=0)) + 1, matrix.shape[0]), dtype=DTYPE_BASE)
    band[offsets, lower.col] = lower.data
    try:
        return cholesky_banded(band, lower=True)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError("Матрица точности должна быть конечной и положительно определённой.") from exc


def _precision(op: OperatorBase, size: int) -> csc_array:
    if op.shape != (size, size) or op.dtype != DTYPE_BASE:
        raise ValueError(f"Матрица точности должна иметь форму ({size}, {size}) и тип float32.")
    matrix = csc_array(op.data)
    if (matrix != matrix.T).nnz:
        raise ValueError("Матрица точности должна быть симметричной.")
    return matrix


class GaussianPriorObjective(ObjectiveBase):
    """Квадратичный априорный штраф для вектора модели (N,)."""

    def __init__(self, mean: ArrayF32, precision: OperatorBase) -> None:
        self.mean = _array(mean, precision.n, "mean")
        _factor(_precision(precision, precision.n))
        self.precision = precision

    def __call__(self, x: ArrayF32) -> DTYPE_BASE:
        delta = _array(x, self.mean.size, "x") - self.mean
        return DTYPE_BASE(0.5) * (delta @ self.precision.matvec(delta))

    def gradient(self, x: ArrayF32) -> ArrayF32:
        return self.precision.matvec(_array(x, self.mean.size, "x") - self.mean)


def _quantiles(mean: ArrayF32, std: ArrayF32, z: float) -> tuple[ArrayF32, ArrayF32, ArrayF32]:
    z = DTYPE_BASE(z)
    if np.ndim(z) or not np.isfinite(z) or z < 0:
        raise ValueError("Коэффициент z должен быть конечным и неотрицательным.")
    width = z * std
    if mean.ndim == 2:
        width = width[:, None]
    return np.exp(mean - width), np.exp(mean), np.exp(mean + width)


class GaussianPosteriorFamily:
    """Общее спектральное разложение для трасс с разными дисперсиями шума."""

    def __init__(self, G: OperatorBase, precision: OperatorBase) -> None:
        g = G.to_numpy()
        if G.dtype != DTYPE_BASE or not np.isfinite(g).all():
            raise ValueError("Оператор G должен содержать конечные числа float32.")
        q = _precision(precision, G.n)
        lam, self._v = eigh(g.T @ g, q.toarray())
        self._lam = np.maximum(lam, DTYPE_BASE(0))
        self._v2 = self._v * self._v
        self.G, self.Q = G, precision

    def _variance(self, sigma_e: float) -> DTYPE_BASE:
        sigma = _positive(sigma_e, "sigma_e")
        return _positive(sigma * sigma, "Дисперсия шума")

    def mean(self, d: ArrayF32, mu: ArrayF32, sigma_e: float) -> ArrayF32:
        d = _array(d, self.G.m, "d", batch=True)
        mu = _array(mu, self.G.n, "mu", batch=True)
        if mu.ndim == 2 and (d.ndim != 2 or mu.shape[1] != d.shape[1]):
            raise ValueError("Число трасс в d и mu должно совпадать.")
        s2 = self._variance(sigma_e)
        prior = self.Q.data @ mu
        if d.ndim == 2 and mu.ndim == 1:
            prior = prior[:, None]
        # Умножаем числитель и знаменатель на дисперсию шума.
        rhs = self.G.data.T @ d + s2 * prior
        denom = self._lam + s2
        if d.ndim == 2:
            denom = denom[:, None]
        return self._v @ ((self._v.T @ rhs) / denom)

    def std(self, sigma_e: float) -> ArrayF32:
        s2 = self._variance(sigma_e)
        return np.sqrt(self._v2 @ (s2 / (self._lam + s2)))

    def quantiles(self, mean: ArrayF32, std: ArrayF32, z: float = 1.2816) -> tuple[ArrayF32, ArrayF32, ArrayF32]:
        return _quantiles(_array(mean, self.G.n, "mean", batch=True), _array(std, self.G.n, "std"), z)


class GaussianPosterior:
    """Апостериорное распределение модели (N,) по данным (m,)."""

    def __init__(self, G: OperatorBase, precision: OperatorBase, sigma_e: float) -> None:
        g = csc_array(G.data)
        if G.dtype != DTYPE_BASE or not np.isfinite(g.data).all():
            raise ValueError("Оператор G должен содержать конечные числа float32.")
        self.G, self.Q = G, precision
        self.sigma_e = _positive(sigma_e, "sigma_e")
        self._s2 = _positive(self.sigma_e * self.sigma_e, "Дисперсия шума")
        q = _precision(precision, G.n)
        h = g.T @ g
        h.data /= self._s2
        self.factor = _factor(h + q)
        self.bandwidth = self.factor.shape[0] - 1
        self._std: ArrayF32 | None = None
        self._logdet_s = (DTYPE_BASE(G.m) * np.log(self._s2) + DTYPE_BASE(2) *
                          (np.log(self.factor[0]).sum() - np.log(_factor(q)[0]).sum()))

    def mean(self, d: ArrayF32, mu: ArrayF32) -> ArrayF32:
        """Возвращает среднее (N,) или (N, k) для данных (m,) или (m, k)."""
        d = _array(d, self.G.m, "d", batch=True)
        mu = _array(mu, self.G.n, "mu", batch=True)
        if mu.ndim == 2 and (d.ndim != 2 or mu.shape[1] != d.shape[1]):
            raise ValueError("Число трасс в d и mu должно совпадать.")
        if d.ndim == 2 and d.shape[1] == 0:
            return np.empty((self.G.n, 0), dtype=DTYPE_BASE)
        prior = self.Q @ mu
        if d.ndim == 2 and mu.ndim == 1:
            prior = prior[:, None]
        rhs = (self.G.data.T @ d) / self._s2 + prior
        return cho_solve_banded((self.factor, True), rhs)

    def std(self) -> ArrayF32:
        """Возвращает стандартные отклонения (N,) по диагонали ковариации."""
        if self._std is None:
            cov = cho_solve_banded((self.factor, True), np.eye(self.G.n, dtype=DTYPE_BASE))
            self._std = np.sqrt(cov.diagonal())
        return self._std.copy()

    def quantiles(self, mean: ArrayF32, z: float = 1.2816) -> tuple[ArrayF32, ArrayF32, ArrayF32]:
        """Возвращает три квантили в физических единицах формы (N,) или (N, k)."""
        mean = _array(mean, self.G.n, "mean", batch=True)
        return _quantiles(mean, self.std(), z)

    def sample(self, mean: ArrayF32, k: int, rng: np.random.Generator) -> ArrayF32:
        """Генерирует k реализаций (N, k), решая систему с транспонированным фактором."""
        mean = _array(mean, self.G.n, "mean")
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
            raise ValueError("Число реализаций k должно быть положительным целым.")
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng должен быть генератором numpy.random.Generator.")
        noise = rng.standard_normal((self.G.n, k), dtype=DTYPE_BASE)
        delta, info = stbtrs(self.factor, noise, uplo="L", trans="T")
        if info:
            raise ValueError("Не удалось решить систему с ленточным фактором.")
        return mean[:, None] + delta

    def log_evidence(self, d: ArrayF32, mu: ArrayF32) -> DTYPE_BASE:
        """Вычисляет логарифм маргинального правдоподобия данных (m,) при среднем (N,)."""
        r = _array(d, self.G.m, "d") - self.G.matvec(_array(mu, self.G.n, "mu"))
        b = self.G.rmatvec(r) / self._s2
        quad = (r @ r) / self._s2 - b @ cho_solve_banded((self.factor, True), b)
        normalizer = DTYPE_BASE(self.G.m) * np.log(DTYPE_BASE(2 * np.pi))
        return DTYPE_BASE(-0.5) * (normalizer + self._logdet_s + quad)
