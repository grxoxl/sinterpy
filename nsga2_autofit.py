from __future__ import annotations

"""NSGA-II autofit for multi-well seismic impedance inversion.

The public entry point is :func:`fit_nsga2_autofit`.
It expects observed seismic curves, impedance curves, and a wavelet bank, then
returns a Pareto front plus representative solutions ready for plotting.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import numpy.typing as npt
from scipy.interpolate import interp1d
from scipy.optimize import minimize as scipy_minimize

from sinterpy.losses import L2Loss
from sinterpy.objective import ModelBasedObjective
from sinterpy.operators import AcousticStationaryOperator
from sinterpy.utils import butter_lowpass_filter


Array = npt.NDArray[np.float32]


@dataclass(frozen=True)
class NSGA2Params:
    """Outer NSGA-II search parameters."""

    n_gen: int = 60
    pop_size: int = 60
    seed: int | None = 7
    log10_lam_range: tuple[float, float] = (-2.5, 2.5)
    inner_maxiter: int = 200
    cache_round_log10_lam: int = 5
    sbx_prob: float = 0.9
    sbx_eta: float = 15.0
    pm_eta: float = 20.0


@dataclass(frozen=True)
class AutofitConfig:
    """Numerical and data-preparation options."""

    dt_ms: float | None = None
    time_key: str = "TWT_MS"
    seismic_key: str = "SEIS"
    impedance_key: str = "AI_WELL"
    prior_cutoff_hz: float = 10.0
    lowpass_order: int = 2
    normalize_wavelets: bool = True
    normalize_objectives: bool = True
    sparse_operator: bool = True
    dtype: Any = np.float32
    penalty: float = 1.0e30
    min_samples: int = 16


@dataclass
class PreparedWell:
    name: str
    t_ms: npt.NDArray[np.float64] | None
    dt_ms: float
    x_well: Array
    d_obs: Array

    @property
    def nt(self) -> int:
        return int(self.x_well.size)


@dataclass
class CandidateFailure:
    key: tuple[Any, ...]
    message: str


@dataclass
class FitResult:
    X: npt.NDArray[np.float64]
    F: npt.NDArray[np.float64]
    pareto_front: list[dict[str, Any]]
    selections: dict[str, dict[str, Any]]
    solutions: dict[str, dict[str, Any]]
    all_X: npt.NDArray[np.float64] | None
    all_F: npt.NDArray[np.float64] | None
    failed_evaluations: list[CandidateFailure]
    wavelet_names: list[str]
    config: AutofitConfig
    nsga2: NSGA2Params

    @property
    def optimal(self) -> dict[str, Any]:
        return self.solutions["compromise"]

    def as_dict(self) -> dict[str, Any]:
        return {
            "X": self.X,
            "F": self.F,
            "pareto_front": self.pareto_front,
            "selections": self.selections,
            "solutions": self.solutions,
            "optimal": self.optimal,
            "all_X": self.all_X,
            "all_F": self.all_F,
            "failed_evaluations": [
                {"key": f.key, "message": f.message} for f in self.failed_evaluations
            ],
            "wavelet_names": self.wavelet_names,
            "config": self.config,
            "nsga2": self.nsga2,
        }


def fit_nsga2_autofit(
    wells: Mapping[str, Any] | Sequence[Any],
    wavelets: Any,
    *,
    preferences: Mapping[str, float] | Sequence[float] = (0.1, 0.9),
    nsga2: NSGA2Params | Mapping[str, Any] | None = None,
    config: AutofitConfig | Mapping[str, Any] | None = None,
    progress: bool = False,
) -> FitResult:
    """Run multi-well NSGA-II autofit.

    Parameters
    ----------
    wells:
        Mapping/list of well data. Each well may be a mapping, a simple object,
        or an object with a ``curves`` DataFrame-like attribute. Required curves
        are seismic and impedance; time is optional if ``config.dt_ms`` is given.
    wavelets:
        Wavelet bank as a list/tuple of arrays, mapping name -> array, or a
        DataFrame-like object whose columns are wavelets and whose index is time.
    preferences:
        Either ``(seismic_percent, well_percent)`` or a mapping with
        ``"seismic"``/``"well"``. Values are normalized internally.
    nsga2:
        Optional :class:`NSGA2Params` or mapping override.
    config:
        Optional :class:`AutofitConfig` or mapping override.
    progress:
        Show a tqdm progress bar if available.

    Returns
    -------
    FitResult
        Contains ``pareto_front`` ready for plotting, ``optimal`` compromise
        solution, and ``solutions`` for best seismic, best well, and compromise.
    """

    cfg = _coerce_dataclass(AutofitConfig, config)
    hp = _coerce_dataclass(NSGA2Params, nsga2)
    w_seis, w_well = _coerce_preferences(preferences)

    prepared_wells = _prepare_wells(wells, cfg)
    common_dt_ms = _common_dt_ms(prepared_wells, cfg.dt_ms)
    dt_s = common_dt_ms / 1000.0
    fs = 1.0 / dt_s
    wavelet_names, wavelet_bank = _prepare_wavelets(
        wavelets,
        target_dt_s=dt_s,
        normalize=cfg.normalize_wavelets,
    )

    if len(wavelet_bank) == 0:
        raise ValueError("wavelet bank is empty")

    problem_cls, callback_cls, nsga2_cls, sampling_cls, sbx_cls, pm_cls, termination_fn, minimize_fn = (
        _import_pymoo()
    )

    cache: dict[tuple[Any, ...], tuple[float, float]] = {}
    failures: list[CandidateFailure] = []

    def decode(x: Sequence[float]) -> tuple[float, int]:
        log10_lam = float(x[0])
        wavelet_idx = int(np.clip(np.round(float(x[1])), 0, len(wavelet_bank) - 1))
        return log10_lam, wavelet_idx

    def solve_candidate(
        log10_lam: float,
        wavelet_idx: int,
        *,
        maxiter: int,
        strict: bool = False,
    ) -> dict[str, Any]:
        lam = float(10.0 ** float(log10_lam))
        wavelet_idx = int(np.clip(int(wavelet_idx), 0, len(wavelet_bank) - 1))
        wavelet = wavelet_bank[wavelet_idx]

        per_well: dict[str, dict[str, Any]] = {}
        f1_sum = 0.0
        f2_sum = 0.0

        for well in prepared_wells:
            try:
                one = _solve_one_well(
                    well,
                    wavelet=wavelet,
                    lam=lam,
                    fs=fs,
                    maxiter=maxiter,
                    cfg=cfg,
                )
            except Exception as exc:
                if strict:
                    raise
                key = (round(float(log10_lam), hp.cache_round_log10_lam), wavelet_idx, well.name)
                failures.append(CandidateFailure(key=key, message=str(exc)))
                return {
                    "f1": cfg.penalty,
                    "f2": cfg.penalty,
                    "lam": lam,
                    "log10_lam": float(log10_lam),
                    "wavelet_idx": wavelet_idx,
                    "wavelet_name": wavelet_names[wavelet_idx],
                    "per_well": per_well,
                    "success": False,
                }

            per_well[well.name] = one
            f1_sum += one["f1"]
            f2_sum += one["f2"]

        return {
            "f1": float(f1_sum),
            "f2": float(f2_sum),
            "lam": lam,
            "log10_lam": float(log10_lam),
            "wavelet_idx": wavelet_idx,
            "wavelet_name": wavelet_names[wavelet_idx],
            "per_well": per_well,
            "success": all(bool(r["success"]) for r in per_well.values()),
        }

    class HyperParamProblem(problem_cls):
        def __init__(self) -> None:
            super().__init__(
                n_var=2,
                n_obj=2,
                n_ieq_constr=0,
                xl=np.array([hp.log10_lam_range[0], 0.0], dtype=float),
                xu=np.array([hp.log10_lam_range[1], float(len(wavelet_bank) - 1)], dtype=float),
                elementwise_evaluation=True,
            )

        def _evaluate(self, x, out, *args, **kwargs) -> None:
            log10_lam, wavelet_idx = decode(x)
            key = (round(log10_lam, hp.cache_round_log10_lam), wavelet_idx)
            if key not in cache:
                result = solve_candidate(
                    log10_lam,
                    wavelet_idx,
                    maxiter=hp.inner_maxiter,
                    strict=False,
                )
                cache[key] = (float(result["f1"]), float(result["f2"]))
            out["F"] = np.array(cache[key], dtype=float)

    class ArchiveCallback(callback_cls):
        def __init__(self, total_gens: int) -> None:
            super().__init__()
            self.total_gens = int(total_gens)
            self.X_all: list[np.ndarray] = []
            self.F_all: list[np.ndarray] = []
            self.pbar = None
            if progress:
                try:
                    from tqdm.auto import tqdm

                    self.pbar = tqdm(total=self.total_gens, desc="NSGA-II generations", leave=True)
                except Exception:
                    self.pbar = None

        def notify(self, algorithm) -> None:
            if self.pbar is not None:
                self.pbar.update(1)

            Xp = algorithm.pop.get("X")
            Fp = algorithm.pop.get("F")
            if Xp is not None and Fp is not None and len(Xp) > 0:
                self.X_all.append(np.array(Xp, dtype=float, copy=True))
                self.F_all.append(np.array(Fp, dtype=float, copy=True))
                if self.pbar is not None:
                    self.pbar.set_postfix(
                        f1_min=f"{np.min(Fp[:, 0]):.3e}",
                        f2_min=f"{np.min(Fp[:, 1]):.3e}",
                    )

            if self.pbar is not None and algorithm.n_gen >= self.total_gens:
                self.pbar.close()

    problem = HyperParamProblem()
    algorithm = nsga2_cls(
        pop_size=int(hp.pop_size),
        sampling=sampling_cls(),
        crossover=sbx_cls(prob=float(hp.sbx_prob), eta=float(hp.sbx_eta)),
        mutation=pm_cls(eta=float(hp.pm_eta)),
        eliminate_duplicates=True,
    )
    archive = ArchiveCallback(total_gens=int(hp.n_gen))

    res = minimize_fn(
        problem,
        algorithm,
        termination_fn("n_gen", int(hp.n_gen)),
        seed=hp.seed,
        save_history=False,
        verbose=False,
        callback=archive,
    )

    X = np.asarray(res.X, dtype=float)
    F = np.asarray(res.F, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if F.ndim == 1:
        F = F.reshape(1, -1)
    _validate_front(X, F)

    all_X = np.vstack(archive.X_all) if archive.X_all else None
    all_F = np.vstack(archive.F_all) if archive.F_all else None

    i_best_seis = int(np.argmin(F[:, 0]))
    i_best_well = int(np.argmin(F[:, 1]))
    i_comp, comp_score, F_norm = select_biased_compromise(
        F,
        w_seis=w_seis,
        w_well=w_well,
        norm="median",
    )

    selections = {
        "best_seis": _selection_dict("best_seis", i_best_seis, X, F, decode, wavelet_names),
        "best_well": _selection_dict("best_well", i_best_well, X, F, decode, wavelet_names),
        "compromise": _selection_dict("compromise", i_comp, X, F, decode, wavelet_names),
    }
    selections["compromise"]["score"] = comp_score
    selections["compromise"]["normalized_objectives"] = F_norm[i_comp].copy()
    selections["compromise"]["weights"] = {"seismic": w_seis, "well": w_well}

    solutions = {
        name: solve_candidate(
            sel["log10_lam"],
            sel["wavelet_idx"],
            maxiter=hp.inner_maxiter,
            strict=False,
        )
        for name, sel in selections.items()
    }

    pareto_front = [
        _selection_dict(f"pareto_{i}", i, X, F, decode, wavelet_names)
        for i in range(len(X))
    ]

    return FitResult(
        X=X,
        F=F,
        pareto_front=pareto_front,
        selections=selections,
        solutions=solutions,
        all_X=all_X,
        all_F=all_F,
        failed_evaluations=failures,
        wavelet_names=wavelet_names,
        config=cfg,
        nsga2=hp,
    )


def select_biased_compromise(
    F: npt.ArrayLike,
    *,
    w_seis: float = 0.3,
    w_well: float = 0.7,
    norm: str = "median",
) -> tuple[int, float, npt.NDArray[np.float64]]:
    """Choose a weighted knee/compromise point from a two-objective Pareto set."""

    F_arr = np.asarray(F, dtype=float)
    if F_arr.ndim != 2 or F_arr.shape[1] != 2:
        raise ValueError("F must have shape (n, 2)")
    if len(F_arr) == 0:
        raise ValueError("F is empty")

    total = float(w_seis) + float(w_well)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("preference weights must sum to a positive finite value")
    w_seis = float(w_seis) / total
    w_well = float(w_well) / total

    if norm == "median":
        scale = np.nanmedian(F_arr, axis=0)
        scale = np.where(np.isfinite(scale) & (np.abs(scale) > 1e-12), scale, 1.0)
        F_norm = F_arr / scale
    elif norm == "minmax":
        fmin = np.nanmin(F_arr, axis=0)
        fmax = np.nanmax(F_arr, axis=0)
        F_norm = (F_arr - fmin) / (fmax - fmin + 1e-12)
    else:
        raise ValueError("norm must be 'median' or 'minmax'")

    score = w_seis * F_norm[:, 0] + w_well * F_norm[:, 1]
    score = np.where(np.isfinite(score), score, np.inf)
    idx = int(np.argmin(score))
    return idx, float(score[idx]), F_norm


def _solve_one_well(
    well: PreparedWell,
    *,
    wavelet: Array,
    lam: float,
    fs: float,
    maxiter: int,
    cfg: AutofitConfig,
) -> dict[str, Any]:
    A = AcousticStationaryOperator(
        wavelet=wavelet,
        nt=well.nt,
        dtype=cfg.dtype,
        sparse=cfg.sparse_operator,
    )

    def predict(m: np.ndarray) -> Array:
        return (A @ np.asarray(m, dtype=cfg.dtype).ravel()).astype(cfg.dtype)

    def predict_grad(m: np.ndarray):
        return A

    x0 = butter_lowpass_filter(
        well.x_well,
        cutoff=float(cfg.prior_cutoff_hz),
        fs=float(fs),
        order=int(cfg.lowpass_order),
    ).astype(cfg.dtype)

    obj = ModelBasedObjective(
        predict=predict,
        predict_grad=predict_grad,
        real=well.d_obs,
        prior=x0,
        misfit_loss=L2Loss(),
        mbi_loss=L2Loss(),
        lam=np.float32(lam),
    )

    res = scipy_minimize(
        fun=lambda m: np.float32(obj(m)),
        x0=x0,
        jac=lambda m: obj.gradient(m).astype(cfg.dtype),
        method="L-BFGS-B",
        options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-12},
    )

    x_est = np.asarray(res.x, dtype=cfg.dtype).ravel()
    d_est = predict(x_est)
    d_resid = well.d_obs - d_est
    x_resid = x_est - well.x_well

    if cfg.normalize_objectives:
        f1_scale = _safe_norm(well.d_obs)
        f2_scale = _safe_norm(well.x_well)
    else:
        f1_scale = 1.0
        f2_scale = 1.0

    return {
        "x_est": x_est,
        "impedance_est": np.exp(x_est).astype(cfg.dtype),
        "d_est": d_est,
        "x0": x0,
        "impedance_prior": np.exp(x0).astype(cfg.dtype),
        "x_well": well.x_well,
        "impedance_well": np.exp(well.x_well).astype(cfg.dtype),
        "d_obs": well.d_obs,
        "t_ms": well.t_ms,
        "f1": float(_safe_norm(d_resid) / f1_scale),
        "f2": float(_safe_norm(x_resid) / f2_scale),
        "success": bool(res.success),
        "nit": int(getattr(res, "nit", -1)),
        "message": str(getattr(res, "message", "")),
    }


def _prepare_wells(
    wells: Mapping[str, Any] | Sequence[Any],
    cfg: AutofitConfig,
) -> list[PreparedWell]:
    items: list[tuple[str, Any]]
    if isinstance(wells, Mapping):
        items = [(str(k), v) for k, v in wells.items()]
    else:
        items = []
        for i, well in enumerate(wells):
            name = _read_value(well, "name", default=f"well_{i}")
            items.append((str(name), well))

    if not items:
        raise ValueError("wells is empty")

    prepared = []
    for fallback_name, well in items:
        name = str(_read_value(well, "name", default=fallback_name))
        seismic = _read_curve(well, cfg.seismic_key, aliases=("seismic", "seis", "d_obs"))
        impedance = _read_curve(
            well,
            cfg.impedance_key,
            aliases=("impedance", "ai", "AI", "AI_WELL", "x_well"),
        )
        t_ms = _read_optional_curve(well, cfg.time_key, aliases=("time", "t", "t_ms", "TWT_MS"))

        seismic_arr = np.asarray(seismic, dtype=float).ravel()
        impedance_arr = np.asarray(impedance, dtype=float).ravel()
        if seismic_arr.size != impedance_arr.size:
            raise ValueError(
                f"[{name}] seismic and impedance lengths differ: "
                f"{seismic_arr.size} vs {impedance_arr.size}"
            )

        if t_ms is not None:
            t_arr = np.asarray(t_ms, dtype=float).ravel()
            if t_arr.size != seismic_arr.size:
                raise ValueError(f"[{name}] time length differs from curves")
        else:
            t_arr = None

        mask = np.isfinite(seismic_arr) & np.isfinite(impedance_arr) & (impedance_arr > 0.0)
        if t_arr is not None:
            mask &= np.isfinite(t_arr)
        if int(np.sum(mask)) < int(cfg.min_samples):
            raise ValueError(f"[{name}] too few valid samples after filtering")

        seismic_arr = seismic_arr[mask]
        impedance_arr = impedance_arr[mask]
        t_valid = t_arr[mask] if t_arr is not None else None

        if t_valid is not None:
            order = np.argsort(t_valid)
            t_valid = t_valid[order]
            seismic_arr = seismic_arr[order]
            impedance_arr = impedance_arr[order]
            dt_ms = float(np.nanmedian(np.diff(t_valid)))
            if not np.isfinite(dt_ms) or dt_ms <= 0:
                raise ValueError(f"[{name}] invalid time sampling")
        elif cfg.dt_ms is not None:
            dt_ms = float(cfg.dt_ms)
        else:
            raise ValueError(f"[{name}] provide time curve or config.dt_ms")

        prepared.append(
            PreparedWell(
                name=name,
                t_ms=t_valid.astype(float) if t_valid is not None else None,
                dt_ms=dt_ms,
                x_well=np.log(impedance_arr).astype(cfg.dtype),
                d_obs=seismic_arr.astype(cfg.dtype),
            )
        )

    return prepared


def _prepare_wavelets(
    wavelets: Any,
    *,
    target_dt_s: float,
    normalize: bool,
) -> tuple[list[str], list[Array]]:
    if _is_dataframe_like(wavelets):
        return _prepare_wavelet_bank_from_frame(wavelets, target_dt_s=target_dt_s, normalize=normalize)

    if isinstance(wavelets, Mapping):
        raw_items = [(str(k), v) for k, v in wavelets.items()]
    else:
        raw_items = [(f"wavelet_{i}", w) for i, w in enumerate(wavelets)]

    names: list[str] = []
    out: list[Array] = []
    for name, w in raw_items:
        arr = np.asarray(w, dtype=np.float32).ravel()
        if arr.size < 2 or not np.any(np.isfinite(arr)):
            continue
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if normalize:
            arr = _normalize(arr)
        names.append(name)
        out.append(arr)

    return names, out


def _prepare_wavelet_bank_from_frame(
    frame: Any,
    *,
    target_dt_s: float,
    normalize: bool,
) -> tuple[list[str], list[Array]]:
    time_raw = np.asarray(frame.index, dtype=float).ravel()
    finite_t = np.isfinite(time_raw)
    if not np.any(finite_t):
        raise ValueError("wavelet frame index must contain finite times")

    t_abs95 = np.nanpercentile(np.abs(time_raw[finite_t]), 95)
    t_s = time_raw / 1000.0 if t_abs95 > 5.0 else time_raw.copy()
    t_min = float(np.nanmin(t_s[finite_t]))
    t_max = float(np.nanmax(t_s[finite_t]))
    tw_new = np.arange(t_min, t_max + 0.5 * target_dt_s, target_dt_s, dtype=float)

    names: list[str] = []
    out: list[Array] = []
    for col in frame.columns:
        y = np.asarray(frame[col], dtype=float).ravel()
        mask = np.isfinite(t_s) & np.isfinite(y)
        if int(np.sum(mask)) < 4:
            continue
        tt = t_s[mask]
        yy = y[mask]
        order = np.argsort(tt)
        tt = tt[order]
        yy = yy[order]
        tt, yy = _collapse_duplicate_x(tt, yy)
        f = interp1d(tt, yy, kind="linear", bounds_error=False, fill_value=0.0, assume_sorted=True)
        w = f(tw_new).astype(np.float32)
        if normalize:
            w = _normalize(w)
        names.append(str(col))
        out.append(w)

    return names, out


def _selection_dict(
    name: str,
    idx: int,
    X: np.ndarray,
    F: np.ndarray,
    decode: Callable[[Sequence[float]], tuple[float, int]],
    wavelet_names: Sequence[str],
) -> dict[str, Any]:
    log10_lam, wavelet_idx = decode(X[idx])
    return {
        "name": name,
        "index": int(idx),
        "f1_seismic": float(F[idx, 0]),
        "f2_well": float(F[idx, 1]),
        "log10_lam": float(log10_lam),
        "lam": float(10.0**log10_lam),
        "wavelet_idx": int(wavelet_idx),
        "wavelet_name": str(wavelet_names[wavelet_idx]),
        "X": np.asarray(X[idx], dtype=float).copy(),
        "F": np.asarray(F[idx], dtype=float).copy(),
    }


def _coerce_dataclass(cls, value):
    if value is None:
        return cls()
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        return cls(**dict(value))
    raise TypeError(f"expected {cls.__name__}, mapping, or None")


def _coerce_preferences(preferences: Mapping[str, float] | Sequence[float]) -> tuple[float, float]:
    if isinstance(preferences, Mapping):
        w_seis = float(preferences.get("seismic", preferences.get("seis", 0.0)))
        w_well = float(preferences.get("well", preferences.get("wells", 0.0)))
    else:
        if len(preferences) != 2:
            raise ValueError("preferences sequence must be (seismic, well)")
        w_seis, w_well = float(preferences[0]), float(preferences[1])
    total = w_seis + w_well
    if not np.isfinite(total) or total <= 0:
        raise ValueError("preferences must sum to a positive finite value")
    return w_seis / total, w_well / total


def _common_dt_ms(wells: Sequence[PreparedWell], explicit_dt_ms: float | None) -> float:
    if explicit_dt_ms is not None:
        dt = float(explicit_dt_ms)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("config.dt_ms must be positive")
        return dt
    dts = np.array([w.dt_ms for w in wells], dtype=float)
    dt = float(np.nanmedian(dts))
    if not np.allclose(dts, dt, rtol=0.0, atol=1e-4):
        raise ValueError(f"wells have inconsistent dt_ms values: {dts.tolist()}")
    return dt


def _read_value(obj: Any, key: str, *, default: Any = None) -> Any:
    if isinstance(obj, Mapping) and key in obj:
        return obj[key]
    if hasattr(obj, key):
        return getattr(obj, key)
    return default


def _read_curve(obj: Any, key: str, *, aliases: Sequence[str]) -> Any:
    value = _read_optional_curve(obj, key, aliases=aliases)
    if value is None:
        names = ", ".join((key, *aliases))
        raise KeyError(f"missing curve; tried {names}")
    return value


def _read_optional_curve(obj: Any, key: str, *, aliases: Sequence[str]) -> Any | None:
    keys = (key, *aliases)
    if isinstance(obj, Mapping):
        for k in keys:
            if k in obj:
                return obj[k]
    for k in keys:
        if hasattr(obj, k):
            return getattr(obj, k)
    curves = getattr(obj, "curves", None)
    if curves is not None:
        for k in keys:
            try:
                if k in curves.columns:
                    return curves[k]
            except Exception:
                pass
            try:
                return curves[k]
            except Exception:
                pass
    return None


def _is_dataframe_like(obj: Any) -> bool:
    return hasattr(obj, "columns") and hasattr(obj, "index") and hasattr(obj, "__getitem__")


def _collapse_duplicate_x(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xu, inv = np.unique(x, return_inverse=True)
    if len(xu) == len(x):
        return x, y
    yu = np.zeros_like(xu, dtype=float)
    cnt = np.zeros_like(xu, dtype=float)
    for i, j in enumerate(inv):
        yu[j] += y[i]
        cnt[j] += 1.0
    return xu, yu / np.maximum(cnt, 1.0)


def _normalize(w: np.ndarray) -> Array:
    arr = np.asarray(w, dtype=np.float32).ravel()
    nrm = float(np.linalg.norm(arr))
    if not np.isfinite(nrm) or nrm <= 0:
        return arr.astype(np.float32)
    return (arr / nrm).astype(np.float32)


def _safe_norm(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    mask = np.isfinite(arr)
    if not np.any(mask):
        return 1.0
    val = float(np.linalg.norm(arr[mask], ord=2))
    if not np.isfinite(val) or val <= 1e-12:
        return 1.0
    return val


def _validate_front(X: np.ndarray, F: np.ndarray) -> None:
    if X.ndim != 2 or X.shape[1] != 2:
        raise RuntimeError(f"NSGA-II returned invalid X shape {X.shape}")
    if F.ndim != 2 or F.shape[1] != 2:
        raise RuntimeError(f"NSGA-II returned invalid F shape {F.shape}")
    if X.shape[0] != F.shape[0] or X.shape[0] == 0:
        raise RuntimeError("NSGA-II returned empty or mismatched Pareto arrays")
    if not np.any(np.isfinite(F)):
        raise RuntimeError("all NSGA-II objective values are non-finite")


def _import_pymoo():
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.callback import Callback
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.operators.sampling.rnd import FloatRandomSampling
        from pymoo.optimize import minimize as pymoo_minimize
        from pymoo.termination import get_termination
    except Exception as exc:
        raise ImportError(
            "fit_nsga2_autofit requires pymoo for NSGA-II. Install it with "
            "`python -m pip install pymoo`."
        ) from exc

    return (
        ElementwiseProblem,
        Callback,
        NSGA2,
        FloatRandomSampling,
        SBX,
        PM,
        get_termination,
        pymoo_minimize,
    )


__all__ = [
    "AutofitConfig",
    "FitResult",
    "NSGA2Params",
    "fit_nsga2_autofit",
    "select_biased_compromise",
]
