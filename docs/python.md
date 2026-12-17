# Python guide

[Documentation index](README.md) · [Project README](../README.md)

## Probability laws and quantile evidence

`Distribution` represents a complete probability law. `QuantileCurve` represents
probability-labelled evidence over its actual interval. Choose according to what
you know about the data:

| Available data | Constructor |
| --- | --- |
| Observed samples, including ties | `Distribution.empirical(samples)` |
| Values with atom probabilities | `Distribution.discrete(values, probabilities)` |
| Uniform density within bins | `Distribution.histogram(edges, probabilities)` |
| A constant | `Distribution.point_mass(value)` |
| Known family and parameters | `Distribution.parametric(family, location=..., scale=..., shape=...)` |
| An atom followed by a conditional tail | `Distribution.hurdle(base, atom_probability=..., atom_location=...)` |
| Probability-labelled values | `QuantileCurve(probabilities, values)` |
| Explicit interpolated sample quantiles | `QuantileCurve.from_samples(samples)` |

All complete laws share `quantile`, `cdf`, `exceedance`, `mass`, `sample`, and
`statistics`. Scalar evaluations return floats; array evaluations preserve shape,
including empty and noncontiguous NumPy arrays, and return read-only arrays.
Probabilities are non-exceedance ranks in `[0, 1]`. Evaluations run natively
without holding the GIL, and long arrays are split across CPU threads with
results identical to a single-threaded evaluation.

```python
from crc_framework import Distribution

law = Distribution.empirical([0, 0, 0, 4])
assert law.quantile(0.5) == 0
assert law.cdf(0) == 0.75                  # P(X <= 0)
assert law.cdf(0, inclusive=False) == 0   # P(X < 0)
assert law.exceedance(0) == 0.25          # P(X > 0)
assert law.exceedance(0, inclusive=True) == 1
assert law.mass(0) == 0.75
assert law.sample((2, 3), seed=42).shape == (2, 3)
```

The empirical constructor always uses the ECDF: ties are atoms and the mean is
the observed sample mean. It records the integer count of each distinct value,
so every cumulative probability is the correctly rounded fraction `K / N`
rather than a sum of rounded masses. Levels such as `0.9` with 30 samples then
select the same order statistic as the exact ECDF, and impact images of an
empirical law keep those exact ranks. Histogram probabilities are masses of bins, rather
than heights. A hurdle places its declared atom at the threshold and conditions
the base strictly above that threshold before allocating the remaining mass.

## Use supplied quantiles directly

A quantile curve interpolates linearly in probability between supplied knots.
For upper-tail return period `T`, explicitly calculate `q = 1 - 1/T`:

```python
import numpy as np
from crc_framework import QuantileCurve

periods = np.array([10, 20, 50, 100, 200, 1000], dtype=float)
curve = QuantileCurve(1 - 1 / periods, [0.5, 0.8, 1.4, 2.0, 3.0, 5.0])
assert curve.quantile(0.9) == 0.5
assert curve.quantile(0.99) == 2.0
```

A query outside `curve.probability_interval` raises `ValueError`. Curves have no
whole-law sampling, CDF, or statistics. They do not implicitly fit, extrapolate,
or clamp. Make completion or conditioning an explicit scientific choice:

```python
from crc_framework import TailCompletion

bounded = curve.complete(TailCompletion(lower=0, upper=8))
conditional = curve.condition(q_min=0.9, q_max=0.999)
```

Finite-endpoint completion adds linear tails to probabilities zero and one.
Conditioning rescales only the chosen probability interval to a complete law.
Both operations retain the original evidence and the modelling choice in their
serialized numerical representation.

## Statistics retain probability mass

Statistics integrate the law, including rare atoms, rather than sampling a
midpoint grid. Each result has an explicit `StatisticStatus`: finite, positive
infinity, negative infinity, or undefined. Undefined values carry diagnostics;
they are not replaced with ordinary zeros.
Standard deviation can remain finite when variance exceeds the floating-point
range.

```python
from crc_framework import Distribution, Statistic, StatisticStatus, Tail

catastrophe = Distribution.discrete([0, 1_000_000], [0.999999, 0.000001])
summary = catastrophe.statistics(
    metrics=[Statistic.MEAN, Statistic.MAXIMUM, Statistic.CVAR],
    level=0.95,
    tail=Tail.UPPER,
)
assert summary.values[Statistic.MEAN].status is StatisticStatus.FINITE
assert abs(summary.values[Statistic.MEAN].value - 1) < 1e-8
assert summary.values[Statistic.MAXIMUM].value == 1_000_000
assert abs(summary.values[Statistic.CVAR].value - 20) < 1e-8
```

For upper-tail CVaR, `level=0.95` averages the upper 5% of rank mass; lower-tail
CVaR averages the lower 5%. A partially included atom contributes exactly its
included mass. Infinite mathematical endpoints remain infinite.

## Fit the evidence you actually have

Fitting requires a family or explicit candidates. Framework fitting
specifications are also the SDK's scientific specifications.

```python
from crc_framework import (
    DistributionFamily, SampleEstimator, SampleFit, fit_samples,
)

fit = fit_samples(
    [0.1, 0.2, 0.4, 0.7, 1.1, 1.8],
    SampleFit(
        family=DistributionFamily.GENERALIZED_EXTREME_VALUE,
        estimator=SampleEstimator.L_MOMENTS,
    ),
)
median = fit.distribution.quantile(0.5)
assert fit.record.converged
assert fit.record.estimator is SampleEstimator.L_MOMENTS
ks = fit.diagnostic.ks_statistic
```

Maximum likelihood requires successful likelihood optimization. Moment
initialization is not reported as successful maximum likelihood. Estimator
alternatives execute only when supplied through `SampleFit.fallbacks`, and all
attempts remain in the fit record. `FitError.record` contains those attempts
and their failure messages.

For probability-labelled evidence, use `fit_quantiles` and the appropriate
specification. Supplied quantile knots are never treated as observations:

```python
from crc_framework import DistributionFamily, QuantileFit, fit_quantiles

fit = fit_quantiles(
    curve,
    QuantileFit(family=DistributionFamily.GUMBEL_RIGHT),
)
```

`CensoredQuantileFit` models knots recorded at or below a declared censoring
location. `HurdleQuantileFit` places a point mass at `atom_location` (default
`0`) below a fitted tail. With `atom_probability=None` the mass is read from
the evidence: the largest probability among the knots at `atom_location`. That
needs at least two such knots, so a curve that only passes through the location
fails the hurdle candidate. `ModelSelection` executes
only its explicit candidate specifications. Sample selection uses
`SelectionCriterion.KOLMOGOROV_SMIRNOV`; quantile selection explicitly uses
`SelectionCriterion.NORMALIZED_ROOT_MEAN_SQUARE_ERROR`. Quantile evidence is
not treated as an independent sample for a KS test. `FitConstraints` apply to the
requested fit; they do not authorize fitting other families.

A `FitResult` contains the law, the selected attempt's typed `diagnostic`, and
a `FitRecord` with the requested
specification, actual estimator, convergence, attempts, the selected attempt
index, effective weights, evidence counts, and engine version. The
`value_interval` records the observed value range. For a quantile fit it
reflects the selected attempt's positive-weight knots and any declared
censoring. Failed quantile fits record the last attempt that used knots. The
`probability_interval` describes the original supplied knots and applies only
to quantile evidence. Reopening a fitted curve checks that its support covers
the recorded values when `require_sample_support=True`.
Sample attempts report their KS statistic and p-value. Quantile attempts report
the residual measures for the requested operation and compare predicted
quantiles at every supplied interior probability. This comparison weights the
knots equally and divides RMSE by their observed value span, so candidates are
scored on the same evidence even when their estimation weights differ.
For censored selection, every candidate must use the same `censor_location`.
Scores compare observations and predicted quantiles at the bound wherever they
are left-censored. Values supplied below the bound are placeholders for the
same observation.
Model selection picks the first converged candidate with the lowest recorded
score. Distribution parameters are available on the fitted law.

The sample fit record counts observations supplied to `fit_samples`. An attempt
that meets its minimum uses the full sample. If every attempted specification
requires more observations, the record keeps the supplied sample range and
reports zero used observations.

## Evaluate impacts explicitly

A resolved `Impact` is a context-free mathematical function. Its input and
output measurements declare the science independently of variable names:

```python
from crc_framework import Distribution, Impact, Ratio

impact = Impact.linear(slope=0.5, input=Ratio(), output=Ratio())
assert impact.evaluate(0.8) == 0.4
law = Distribution.discrete([0, 1], [0.75, 0.25])
assert impact.expectation(law) == 0.125
response = impact.pushforward(law)
assert response.mass(0.5) == 0.25
```

`Impact.sigmoid`, `Impact.tabulated`, and `Impact.binned` share these same
operations. `Impact.expectation` uses an exact calculation when available and
adaptive quadrature otherwise. Pass `method=ExpectationMethod.EXACT` to require
an exact calculation. Unsupported exact requests raise `ImpactError` with
code `exact_method_unavailable`. Pushforwards preserve atoms, including at atom
boundaries for decreasing functions.

Built-in references are selected with `Impact.builtin(BuiltinImpact.INUNDATION)`.
Inspect `reference.requirements` for the input measurement, accepted units,
output, and the actual typed `context_type` constructor. Resolving a reference
validates the required context and produces the same `Impact` type. A variable
name alone never chooses a model.

## Rank scenarios and independent risk

```python
from crc_framework import Distribution, rank_scenarios

scenarios = rank_scenarios(
    Distribution.empirical([0, 0, 0, 4]), probabilities=[0.5, 0.95],
)
assert scenarios[0].lower_rank_mass == 0.5
```

Rank splits label ranks, not threshold probabilities. In this example the mass
at or below the median value is 0.75, despite the lower rank mass being 0.5.
Use `cdf`, `exceedance`, and `mass` for actual threshold events. Request
statistics separately through `Distribution.statistics`.

`BinaryOutcome` declares two states with explicit rank masses and impacts.
`compute_risk(outcomes, levels=[...])` sums independent contributions in their
supplied units and returns VaR, upper-tail CVaR, and attribution. VaR selects
the lowest impact whose cumulative probability, rounded to floating-point
precision, reaches the requested level. VaR attribution averages equally
valued states by their probability masses. CVaR uses the unrounded cutoff. When
the CVaR cutoff includes only part of a tied value's mass, each tied state
contributes the same fraction of its mass. Branch limits are enforced before
allocation. Outcome identities must be unique.

## Summarize insured annual losses

`PolicyTerms` applies a monetary deductible and limit, then multiplies by the
insurer's share. The default terms pass through ground-up loss. If the
deductible is a fraction of total insured value, multiply by that value first.
Use a common currency and valuation basis for every interest.

```python
from crc_framework import PolicyTerms, summarize_annual_losses

terms = PolicyTerms(deductible=5_000, limit=15_000, share=0.8)
assert terms.insured_loss(100_000, 0.26) == 12_000

# Each entry represents the same year in the portfolio and component samples.
warehouse = [0, 0, 0, 10, 0, 20, 0, 20]
office = [0, 0, 0, 0, 10, 10, 30, 30]
totals = [left + right for left, right in zip(warehouse, office, strict=True)]
summary = summarize_annual_losses(
    totals,
    total_insured_value=200_000,
    levels=[0.8125],
    return_periods=[100, 250],
    components={"warehouse": warehouse, "office": office},
)

assert summary.average_annual_loss == 16.25
tail = summary.at(0.8125)
assert tail.value_at_risk == 30
assert tail.contributions is not None
assert abs(sum(tail.contributions.values()) - tail.conditional_value_at_risk) < 1e-12
```

The summary retains zero-loss years and selects VaR and aggregate exceedance
probability (AEP) return levels from cumulative annual counts. At a rank of
`5 / 6`, it selects the fifth ordered loss from six years. Each AEP point
reports the nominal probability `1 / T` and the observed probability of a
loss strictly greater than its threshold. CVaR averages the requested upper
rank mass. `boundary_years` counts the years tied at VaR, and `boundary_weight`
is the fraction of each such year included in CVaR. `nominal_tail_years` scales
the requested tail probability by the trial count. Aligned components also
give the signed difference between the sum of standalone VaRs and portfolio
VaR. When total insured value is zero, `loss_cost` is `None` and `diagnostics`
records the reason.

## Simulate annual losses for one peril

Use `InsuredInterest` when you have a mean damage curve and resolved policy
terms for each interest. Express the curve in non-exceedance ranks with damage
ratios in `[0, 1]`, including both rank endpoints. Evaluate vulnerability at the
hazard knots before constructing the damage curve. The simulator interpolates
between those damage ratios. Supply explicit `TailCompletion` endpoints when
completing partial evidence is appropriate for the book.

```python
from crc_framework import (
    AnnualLossSpec,
    InsuredInterest,
    PolicyTerms,
    QuantileCurve,
    simulate_annual_losses,
    summarize_annual_losses,
)

book = [
    InsuredInterest(
        "warehouse",
        longitude=-75.0,
        latitude=45.0,
        total_insured_value=100_000,
        damage_curve=QuantileCurve([0, 0.9, 1], [0, 0.2, 0.7]),
        terms=PolicyTerms(deductible=5_000, limit=30_000, share=0.8),
    ),
]
spec = AnnualLossSpec.reference()
run = simulate_annual_losses(book, spec=spec, include_components=True)
summary = summarize_annual_losses(
    run.totals,
    total_insured_value=run.total_insured_value,
    components=run.components,
)
assert len(run.trial_ids) == summary.trial_count == 20_000
```

Use one currency and valuation basis for the book. Each simulated year draws
one severity per location, applies primary policy terms, and sums the insured
losses. This gives an annual aggregate loss proxy gross of reinsurance.

The reference configuration uses 20,000 trials, seed `20261027`, peak latent
correlation 0.4, decay length 150 km, and Beta secondary uncertainty with a
coefficient of variation of 0.3. Dependence decays with great-circle distance.
Set `repair_tolerance` to allow an eigenvalue floor of `1e-8` with the
specified maximum change to any matrix entry. A repaired run reports its
original minimum eigenvalue and maximum entry change. Supply
`calibration_source` to record the label of a peril-specific calibration.

### Choose secondary damage uncertainty

`secondary_uncertainty` sets how each interest's damage ratio varies around
its mean after the correlated primary rank is drawn. It is idiosyncratic: one
draw per interest and year, from the secondary stream.

```python
from crc_framework import SecondaryUncertainty

beta = AnnualLossSpec(secondary_uncertainty=SecondaryUncertainty.beta(0.3))
lognormal = AnnualLossSpec(
    secondary_uncertainty=SecondaryUncertainty.lognormal(0.3, upper=1.0)
)
deterministic = AnnualLossSpec(secondary_uncertainty=SecondaryUncertainty.beta(0))
```

- `SecondaryUncertainty.beta(cv)` draws a Beta damage ratio on `[0, 1]` with
  the mean damage ratio and coefficient of variation `cv`. The variance is
  capped just below `m (1 - m)`, so the mean is kept exactly. This is the
  reference model. `cv=0` uses the mean damage ratio directly.
- `SecondaryUncertainty.lognormal(sigma, upper=1.0)` multiplies the mean
  damage ratio by `exp(sigma Z - sigma^2 / 2)` and caps the result at `upper`
  in `(0, 1]`. The factor has mean one, and its upper tail is heavier than
  the Beta's. The cap lowers the realised mean when draws reach it. Each
  lognormal draw consumes one normal even when the mean is zero, so an
  interest's mean never shifts the draws of the interests after it.

At the same dispersion the two agree closely: a lognormal `sigma` has
coefficient of variation `sqrt(exp(sigma^2) - 1)`, about 0.307 for
`sigma=0.3`. They differ in the tail.

`SecondaryUncertainty.sample(mean_damage_ratios, seed=..., stream=...)` draws
one damage ratio per mean, in order, from the secondary stream that
`simulate_annual_losses` uses with that seed and `secondary_stream`.
`simulate_separate_peril_losses` gives each peril its own stream; pass
`peril="river-flood"` to draw that peril's. Use it when a model
outside the simulator, such as a basis-risk wedge between an index and a
loss, needs the same damage noise. `to_json()` and `from_json()` record the
model.

For paired runs, reuse the same interest IDs, coordinates, and spec. The
simulator sorts interests by ID and uses a versioned ChaCha12 primary stream.
Select a different `secondary_stream` for independent damage uncertainty in
the paired run. Trial IDs are zero-based. Replay has been verified across
block sizes and input ordering on the same build.

### Keep the primary ranks

Set `include_ranks=True` to keep the annual non-exceedance rank that drove
each interest's damage in every trial. `primary_ranks` has shape
`(trials, interests)`, with columns in `interest_ids` order (sorted by ID).
The rank is what the damage curve was evaluated at, before secondary
uncertainty, so the same hazard curve maps it back to the hazard value of
that simulated year. A cover that pays on that hazard index can then be
compared with the insured loss trial by trial. Ranks depend only on the book,
seed and spatial dependence: they do not change with the secondary model or
the secondary stream.

```python
run = simulate_annual_losses(book, spec=spec, include_ranks=True)
assert run.primary_ranks is not None
warehouse_ranks = run.primary_ranks[:, run.interest_ids.index("warehouse")]
```

An index location that is not an insured interest can join the book with a
zero total insured value, so it shares the spatial dependence without adding
loss.

The dense simulator checks estimated numerical memory and work before
factorization. `memory_limit` is in bytes. Keep `include_components` and
`include_ranks` off when you need only the portfolio totals. With components
or ranks enabled, all arrays share the same trial IDs. NumPy reference comparisons use
independent RNG streams and sampling tolerances. CVaR uses the exact
requested tail mass, including fractional mass at a tied cutoff.

## Combine annual losses with separate peril terms

Use `simulate_separate_peril_losses` for a book whose coverages apply their
deductible, limit, and share separately to each peril. Every peril must have
the same interests, coordinates, and insured values in a common currency
and valuation basis. Each peril supplies its own damage curves and terms.
The portfolio counts each interest's insured value once. The insured losses
from separately responsive coverages can sum to more than that value.

Choose cross-peril dependence explicitly. Use `PerilDependence.independent()`
when the model assumes independent perils. For a calibrated model, supply a
positive definite latent Gaussian matrix with `from_correlation`, or estimate
one with `calibrate` from aligned annual non-exceedance ranks observed at the
same scale. Each row represents the same observation year across perils.
Ranks must be strictly inside `(0, 1)`. The observed sequence must vary for
every peril and have more years than perils. `calibrate` correlates the
standard-normal scores and records the calibration label, observation count,
and rank checksum. Perfect or linearly dependent ranks require a separately
justified positive definite calibration before simulation.

```python
from crc_framework import PerilDependence, simulate_separate_peril_losses

flood = "river-flood"
wind = "windstorm"
wind_book = [
    InsuredInterest(
        "warehouse",
        longitude=-75.0,
        latitude=45.0,
        total_insured_value=100_000,
        damage_curve=QuantileCurve([0, 0.9, 1], [0, 0.1, 0.5]),
        terms=PolicyTerms(deductible=10_000, limit=25_000),
    ),
]
dependence = PerilDependence.calibrate(
    [flood, wind],
    [[0.1, 0.2], [0.25, 0.5], [0.5, 0.3], [0.7, 0.65], [0.9, 0.85]],
    calibration_source="illustrative aligned annual ranks",
)
combined = simulate_separate_peril_losses(
    {flood: book, wind: wind_book},
    dependence=dependence,
    spec=spec,
    include_components=True,
)
assert combined.total_insured_value == 100_000
assert combined.components is not None and set(combined.components) == {flood, wind}
```

One `AnnualLossSpec` supplies the common spatial correlation law and damage
variability. The joint model multiplies the latent correlation between
perils by the spatial correlation between locations. Secondary draws use
distinct streams for each peril. Keep the book, peril identities, dependence,
and simulation specification fixed for paired runs, and choose a distinct
secondary stream for each run. Optional components carry each peril's
insured annual totals. Passing them to `summarize_annual_losses` attributes
the portfolio tail to perils. With `include_ranks=True`, `primary_ranks` has
shape `(trials, perils, interests)`, in `perils` and `interest_ids` order.

For a dense book, the spatial factorization is shared across perils. Drawing
annual ranks still requires a dense spatial transform per peril and trial.
The work and memory checks account for the full combined run. The
[synthetic benchmark](../tools/benchmark_annual_loss.py) exercises the same
simulator and reports runtime, sample size, and rejections at the default limits.

## Serialization and reference geography

`Distribution`, `QuantileCurve`, fitting specifications, and impacts have typed
`to_json` representations. Numerical objects use format `1.0`, fitting
specifications format `1.1`, and resolved impacts format `2.0`. Load them with the corresponding type's `from_json`; historical
curve dictionaries and impact envelopes are rejected.

`lookup_continent`, `lookup_ipcc_region`, and `lookup_geography` accept integer H3
cells and return reference values or `None`. They do not invent geographic
context when an entry is absent.
