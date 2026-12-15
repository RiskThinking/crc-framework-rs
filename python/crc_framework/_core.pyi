from collections.abc import Sequence
from typing import TypeAlias


__version__: str

def validate_document(schema: str, text: str) -> None: ...
def validate_structure(schema: str, text: str) -> None: ...
def unit_conversion(source: str, target: str) -> tuple[float, float]: ...
def validate_unit_conversion(
    measurement: str, source: str, target: str, scale: float, offset: float
) -> None: ...
def validate_fitted_curve(
    record: str, curve: str, variable: str, provenance: str
) -> None: ...

class NativeNumericalDocument:
    def __init__(self, text: str) -> None: ...
    def quantile(self, probability: float) -> float: ...
    def quantiles(self, probabilities: Sequence[float]) -> list[float]: ...
    def inverse_survival(self, probability: float) -> float: ...
    def impact_source(self) -> NativeImpactSource: ...
    def hurdle_atoms(self) -> list[tuple[float, float]]: ...
    def hurdle_cdf(self, values: Sequence[float], inclusive: bool) -> list[float]: ...
    def hurdle_exceedance(
        self, values: Sequence[float], inclusive: bool
    ) -> list[float]: ...
    def hurdle_mass(self, values: Sequence[float]) -> list[float]: ...
    def hurdle_integral(
        self, lo: float, hi: float, moment: tuple[float, bool, float], survival: bool
    ) -> float: ...
    def finite_cvar(self, level: float, upper: bool) -> float | None: ...

class NativeNumericalLaw:
    def __init__(self, text: str) -> None: ...
    @staticmethod
    def parametric(
        family: str, location: float, scale: float, shape: float | None = None
    ) -> NativeNumericalLaw: ...
    @staticmethod
    def point_mass(value: float) -> NativeNumericalLaw: ...
    @staticmethod
    def histogram(
        edges: Sequence[float], probabilities: Sequence[float]
    ) -> NativeNumericalLaw: ...
    @staticmethod
    def quantile_law(
        probabilities: Sequence[float], values: Sequence[float]
    ) -> NativeNumericalLaw: ...
    @staticmethod
    def hurdle(
        base: NativeNumericalLaw, atom_probability: float, atom_location: float
    ) -> NativeNumericalLaw: ...
    def support(self) -> tuple[float, float]: ...
    def atoms(self) -> list[tuple[float, float]]: ...
    def quantile(self, values: bytes) -> bytes: ...
    def cdf(self, values: bytes, inclusive: bool) -> bytes: ...
    def mass(self, values: bytes) -> bytes: ...
    def exceedance(self, values: bytes, inclusive: bool) -> bytes: ...
    def quantile_at(self, probability: float) -> float: ...
    def cdf_at(self, value: float, inclusive: bool) -> float: ...
    def mass_at(self, value: float) -> float: ...
    def exceedance_at(self, value: float, inclusive: bool) -> float: ...
    def inverse_survival(self, probability: float) -> float: ...
    def integral(
        self, lo: float, hi: float, moment: tuple[float, bool, float], survival: bool
    ) -> float: ...
    def mean_deviation(self) -> tuple[float, float]: ...
    def finite_cvar(self, level: float, upper: bool) -> float | None: ...

def rank_risk(
    outcomes: Sequence[tuple[str, float, float, float, float]],
    levels: Sequence[float],
    max_branches: int | None = ...,
) -> tuple[int, list[tuple[float, float, float, list[tuple[str, float, float]]]]]: ...

class NativePolicyTerms:
    def __init__(
        self, deductible: float, limit: float | None, share: float
    ) -> None: ...
    def insured_losses(
        self, total_insured_value: float, damage_ratios: Sequence[float]
    ) -> list[float]: ...

class NativeSecondaryUncertainty:
    @staticmethod
    def beta(cv: float) -> NativeSecondaryUncertainty: ...
    @staticmethod
    def lognormal(sigma: float, upper: float) -> NativeSecondaryUncertainty: ...
    def sample(
        self,
        mean_damage_ratios: Sequence[float],
        seed: int,
        stream: int,
        peril: str | None,
    ) -> bytes: ...

class NativeAnnualLossSpec:
    def __init__(
        self,
        trials: int,
        seed: int,
        peak_correlation: float,
        decay_length_km: float,
        secondary_uncertainty: NativeSecondaryUncertainty,
        repair_tolerance: float | None,
    ) -> None: ...

class NativeInsuredInterest:
    def __init__(
        self,
        id: str,
        coordinates: tuple[float, float],
        total_insured_value: float,
        knots: tuple[Sequence[float], Sequence[float]],
        terms: NativePolicyTerms,
    ) -> None: ...

_NativeAnnualLossSimulation: TypeAlias = tuple[
    bytes,
    list[tuple[str, bytes]] | None,
    float,
    str,
    tuple[float, float] | None,
    list[str],
    bytes | None,
]

def simulate_annual_losses(
    interests: Sequence[NativeInsuredInterest],
    spec: NativeAnnualLossSpec,
    execution: tuple[bool, bool, int, int, int, int],
) -> _NativeAnnualLossSimulation: ...
def simulate_separate_peril_losses(
    perils: Sequence[tuple[str, Sequence[NativeInsuredInterest]]],
    cross_peril_correlation: Sequence[Sequence[float]] | None,
    spec: NativeAnnualLossSpec,
    execution: tuple[bool, bool, int, int, int, int],
) -> _NativeAnnualLossSimulation: ...
def validate_peril_correlation(correlation: Sequence[Sequence[float]]) -> None: ...

_NativeAnnualLossLevel: TypeAlias = tuple[
    float, float, float, float | None, list[tuple[str, float]] | None, float, int, float
]
_NativeAnnualLossExceedance: TypeAlias = tuple[float, float, float, float, float]
_NativeAnnualLossSummary: TypeAlias = tuple[
    int,
    float,
    float,
    float,
    float,
    float | None,
    list[_NativeAnnualLossLevel],
    list[_NativeAnnualLossExceedance],
]

def summarize_annual_losses(
    totals: Sequence[float],
    total_insured_value: float,
    levels: Sequence[float],
    return_periods: Sequence[float],
    components: Sequence[tuple[str, Sequence[float]]] | None = ...,
) -> _NativeAnnualLossSummary: ...

class NativeFitParameters:
    family: str
    shape: float | None
    location: float
    scale: float

class NativeFitResult:
    distribution: NativeFitParameters
    ks_statistic: float
    ks_pvalue: float
    rmse: float
    r_squared: float
    iterations: int
    evaluations: int

class NativeQuantileFitResult:
    distribution: NativeFitParameters
    rmse: float
    weighted_r_squared: float
    maximum_absolute_residual: float
    iterations: int
    evaluations: int

class NativeCensoredQuantileFitResult:
    distribution: NativeFitParameters
    rmse: float
    weighted_r_squared: float
    maximum_absolute_residual: float
    iterations: int
    evaluations: int
    negative_log_likelihood: float
    residual_scale: float
    residual_scale_floor: float
    censored_point_count: int
    uncensored_point_count: int

class NativeHurdleQuantileFitResult:
    base_distribution: NativeFitParameters
    tail_rmse: float
    tail_weighted_r_squared: float
    tail_maximum_absolute_residual: float
    tail_point_count: int
    iterations: int
    evaluations: int
    atom_point_count: int

def fit_samples(
    samples: Sequence[float],
    family: str,
    estimator: str,
    *,
    minimum_value: float | None = ...,
    maximum_value: float | None = ...,
    probability: float | None = ...,
    require_sample_support: bool = ...,
) -> NativeFitResult: ...
def fit_quantiles(
    probabilities: Sequence[float],
    values: Sequence[float],
    family: str,
    weights: Sequence[float] | None = ...,
    *,
    minimum_value: float | None = ...,
    maximum_value: float | None = ...,
    probability: float | None = ...,
    require_sample_support: bool = ...,
) -> NativeQuantileFitResult: ...
def fit_censored_quantiles(
    probabilities: Sequence[float],
    values: Sequence[float],
    family: str,
    censor_location: float = ...,
    residual_scale_floor_ratio: float = ...,
    weights: Sequence[float] | None = ...,
    *,
    minimum_value: float | None = ...,
    maximum_value: float | None = ...,
    probability: float | None = ...,
    require_sample_support: bool = ...,
) -> NativeCensoredQuantileFitResult: ...
def fit_hurdle_quantiles(
    probabilities: Sequence[float],
    values: Sequence[float],
    family: str,
    atom_probability: float,
    atom_location: float = ...,
    weights: Sequence[float] | None = ...,
    *,
    minimum_value: float | None = ...,
    maximum_value: float | None = ...,
    probability: float | None = ...,
    require_sample_support: bool = ...,
) -> NativeHurdleQuantileFitResult: ...
def lookup_ipcc_region(cell: object) -> str | None: ...
def lookup_continent(cell: object) -> str | None: ...
def lookup_geography(cell: object) -> dict[str, object] | None: ...

class ImpactError(Exception):
    code: str
    path: str

class NativeImpactExpression:
    @staticmethod
    def from_json(text: str) -> NativeImpactExpression: ...
    def canonical_json(self) -> str: ...
    def evaluate_value(self, value: float) -> float: ...
    def evaluate_values(self, values: Sequence[float]) -> list[float]: ...
    def expectation(self, source: NativeImpactSource, exact: bool) -> float: ...
    def pushforward(self, source: NativeImpactSource) -> NativeImpactDistribution: ...

class NativeImpactSource:
    @staticmethod
    def histogram(
        edges: Sequence[float], weights: Sequence[float]
    ) -> NativeImpactSource: ...
    @staticmethod
    def discrete(
        support: Sequence[float],
        probabilities: Sequence[float],
        counts: Sequence[int] | None = None,
    ) -> NativeImpactSource: ...
    @staticmethod
    def curve(
        curve_kind: str,
        curve_type: str,
        curve_shape: float | None = ...,
        curve_location: float | None = ...,
        curve_scale: float | None = ...,
        curve_atom_probability: float | None = ...,
        curve_atom_location: float | None = ...,
        curve_probabilities: Sequence[float] | None = ...,
        curve_values: Sequence[float] | None = ...,
    ) -> NativeImpactSource: ...

class NativeImpactDistribution:
    def exact_mean_deviation(self) -> tuple[float, float] | None: ...
    def atoms(self) -> list[tuple[float, float]]: ...
    def integral(
        self, lo: float, hi: float, moment: tuple[float, bool, float], survival: bool
    ) -> float: ...
    def quantile(self, probability: float) -> float: ...
    def inverse_survival(self, probability: float) -> float: ...
    def quantiles(self, probabilities: Sequence[float]) -> list[float]: ...
    def threshold_probabilities(
        self, values: Sequence[float], inclusive: bool, exceedance: bool
    ) -> list[float]: ...

class NativeImpactReference:
    @staticmethod
    def from_json(text: str) -> NativeImpactReference: ...
    def resolve(
        self,
        cell: str | None = ...,
        country: str | None = ...,
        continent: str | None = ...,
        building_type: str | None = ...,
        historic_mean: float | None = ...,
    ) -> NativeImpactExpression: ...

def impact_registry_identity() -> tuple[str, str, str, str]: ...
def impact_registry_manifest_json() -> str: ...
def impact_registry_country_choices(
    factor: str, building_type: str | None = ...
) -> list[str]: ...
