# Versioning and releases

[Documentation index](README.md) · [Project README](../README.md)

## 1.3.0

Python gains insured annual losses: primary policy terms, a seeded annual loss
simulator with spatial dependence, separately insured perils, and loss
summaries. Install with `python -m pip install --upgrade crc-framework` or
`npm install @climateriskcommons/crc-framework`. crc-sdk 1.3.0 requires this
release. The JavaScript interface is unchanged.

### Insured annual losses

- `PolicyTerms` applies a deductible, a limit and a share to ground-up loss,
  and `summarize_annual_losses` reports average annual loss, VaR, CVaR,
  aggregate exceedance return levels and component tail contributions from
  annual loss samples, zero-loss years included.
  [Summarize insured annual losses](python.md#summarize-insured-annual-losses)
- `simulate_annual_losses` simulates one peril for a book of `InsuredInterest`
  damage curves and terms under an `AnnualLossSpec`. Primary ranks are drawn
  from a versioned ChaCha12 stream with latent Gaussian dependence that decays
  with distance, so a seed and spec replay the same trials. `include_components`
  keeps each interest's losses and `include_ranks` the rank that drove each
  interest's damage, for comparing an index with the loss trial by trial.
  [Simulate annual losses for one peril](python.md#simulate-annual-losses-for-one-peril)
- `SecondaryUncertainty` sets how damage varies around its mean:
  `beta(cv)`, the reference with `cv=0.3`, or `lognormal(sigma, upper=...)`, a
  mean-one factor with a cap. `SecondaryUncertainty.sample` draws the
  simulator's secondary stream outside it.
  [Choose secondary damage uncertainty](python.md#choose-secondary-damage-uncertainty)
- `simulate_separate_peril_losses` applies each peril's own terms and sums the
  payouts, with cross-peril dependence that is either independent, declared
  with `PerilDependence.from_correlation`, or calibrated from aligned annual
  ranks with `PerilDependence.calibrate`.
  [Combine annual losses with separate peril terms](python.md#combine-annual-losses-with-separate-peril-terms)
- crc-sdk's `annual-loss` format `1.0` records these results. The framework
  produces them and keeps no copy of the schema.

### Other changes

- Skew-normal quantile fits search the shape directly, like the other
  families, instead of running a simplex. A 999-knot fit takes about 75 ms
  instead of 4 to 8 s and reaches the same or a lower error, so a
  `ModelSelection` with a skew-normal candidate is no longer dominated by it.
- Measurement equality compares canonical text that each measurement keeps
  from first use, and `Measurement.from_json` shares one validated instance
  per distinct text. crc-sdk's `CRCOpen().inspect()` makes about 157,000
  comparisons on the current release; repeated calls take 0.4 to 0.5 s
  instead of 2.5 to 2.7 s.
- spei uses the country's row in each of the national energy and water
  consumption tables that has it and the world (`WLD`) row in the other.
  Before, a country missing from either table had no spei impact; 151
  countries, such as DEU, have an energy row but no water row. spei's country
  choices are now the 166 countries of either table, including `WLD`. A
  country in neither table still fails with `missing_table_key`.

### Upgrading from 1.2

- **Changes that alter results:** spei now resolves for countries that
  failed with `missing_table_key` in 1.2. Skew-normal fits can reach a lower
  error than in 1.2, so their parameters, and a selection that includes them,
  may differ.
- **Saved built-in models:** the spei tables changed, so the built-in models
  move from version `2026.10.1` to `2026.12.1` with a new manifest digest. An
  `ImpactReference`, or an `Impact` resolved from one, saved with 1.2 no
  longer reads: it fails with `registry_unavailable` and names both versions.
  Resolve the model again with `Impact.builtin` and regenerate documents that
  embed it. Other built-in tables are unchanged, so the resolved functions
  are the same apart from spei.
- **Formats:** all artifact formats keep their versions. The scientific
  contracts are regenerated for spei's country choices and the built-in
  models version.
- **Rust:** the crate root of `crc-framework-core` no longer exports the 0.x
  weighted-average `compute_risk`, `compute_spanning_set`, `RiskResult`,
  `RiskAttribution` and `SpanningBranch`. Use `crc_framework_core::rank`, as
  [Rust: crate-root risk functions](migration-v1.md#rust-crate-root-risk-functions)
  describes. The `sampling` feature now also depends on `nalgebra`,
  `rand_chacha` and `rand_distr`.

## 1.2.0

Fitting large quantile tables is many times faster, and Rust code reads every
canonical numerical value through the `Distribution` trait. Install with
`python -m pip install --upgrade crc-framework` or
`npm install @climateriskcommons/crc-framework`. crc-sdk 1.2.0 requires this
release.

- Quantile fits without a hurdle find the least-squares optimum directly: for
  each trial shape the location and scale are solved exactly, so only the shape
  is searched. On 999-knot curves, GEV fits take 1.1 ms instead of 21 ms and
  Gumbel fits 0.12 ms instead of 1.4 ms. Skew-normal fits and fits whose
  optimum violates their constraints search as before.
- Hurdle tails are fitted the same way, for each trial shape and truncation
  point, so a 999-knot GEV hurdle fit takes 5.7 ms instead of 197 ms. Gumbel
  and generalized Pareto tails search their single parameter to full
  precision. Fits under `FitBounds(maximum_value=...)` keep the support at or
  below the maximum exactly.
- `HurdleQuantileFit(atom_probability=None)` reads the point mass from the
  evidence: the largest probability among the knots at `atom_location`, which
  stays an explicit value with default `0`. It needs at least two knots there,
  so one specification can fit curves with and without a run of zeros inside a
  `ModelSelection`.
- Python bookkeeping around native fits is lighter. A twelve-candidate
  selection on real 201-knot curves runs 12% faster.
- In Rust, `Numerical` implements `Distribution`, so code written against the
  trait (`calculate_statistics`, `generate_microscores`, CDF queries) reads
  every canonical value directly, including discrete counts. Quantile evidence
  keeps its knots' probability interval as its support, and its `cdf` is NaN
  outside the knots' values.

### Upgrading from 1.1

- **Changes that alter results:** fitted parameters can move toward the true
  least-squares optimum, so they may differ slightly from 1.1 for the same
  evidence. On the real quantile tables tested, no fit is further from the
  evidence than before, and many are closer.
- **Formats:** the fitting format moves to `1.1`, which allows a null
  `atom_probability`. Every 1.0 fitting document is a valid 1.1 document, and
  documents that do not use the inferred atom still read with 1.0 readers.
  Numerical, dataset, taxonomy and other formats keep their versions.
- **JavaScript:** `DocumentSchema.FITTING_RECORD` and
  `DocumentSchema.FITTING_SPECIFICATION` name fitting 1.1. Code that compares
  these URLs with stored documents should accept 1.0 and 1.1.
- **Documentation correction:** the built-in frost-day, freeze-thaw and
  maximum daily precipitation thresholds are return levels of a 1984–2023
  historic ensemble, not of 1985–2024 as the 1.1.0 notes said. The thresholds
  and model behaviour are unchanged. Cyclone damage applies RiskThinking's own
  impact function to 10-minute sustained STORM winds, as in 1.1.

## 1.1.0

Built-in impact models now carry the calibration facts the RiskThinking
science team confirmed, so more of them bind to data. Fire-weather damage
applies only in the wildland-urban interface.

- Seven models establish their input facts and bind to data that declares
  them exactly: frost days and freeze-thaw cycles (0 °C, per year), maximum
  daily precipitation (1-day accumulation), cyclone wind (10-minute sustained,
  annual maximum), maximum daily wind (no averaging), SPEI (monthly) and
  cooling degree days (18 °C base, per year). Their per-cell thresholds are
  return levels of the 1985–2024 historic baseline. The
  [measurements guide](measurements.md#published-models) lists each model's
  input facts.
- `BuiltinImpact.FIRE_WEATHER_INDEX` requires
  `WildfireContext(wildland_urban_interface=...)` and refuses to resolve
  without it. Outside the interface the response is zero damage. Bind the
  field to an asset column to decide it per asset. A saved fire-weather
  impact resolved without this context no longer re-resolves.
- `BuiltinImpact.HOT_DAYS` is retired. `Impact.builtin` warns with
  `DeprecationWarning`, binding it to data fails with `model_retired`, and
  saved documents that name it still read. crc-framework 2.0 removes it.
- The crop-yield models (`COOLING_DEGREE_DAYS_CROP_YIELD`,
  `CONSECUTIVE_DRY_DAYS`) keep their unestablished facts until the fitting
  definitions are published.

The impact context format moves to `1.1`, which adds `wildfire_context`. Every
1.0 context document is a valid 1.1 document. Other formats are unchanged.

## 1.0.1

A performance release with no interface or format changes. Distributions are
built from typed values instead of a JSON round trip, and a hurdle reuses its
base law. `Distribution.from_json` validates its text once. Scalar queries
call native code directly, and array queries pass contiguous bytes instead of
Python lists. Long arrays are evaluated across CPU threads without the GIL,
with results identical to single-threaded evaluation. Transformed laws release
the GIL during quantile and inverse-survival inversion.

## 1.0.0

This major release replaces the public Python and JavaScript interfaces. Python
exposes complete probability laws as `Distribution` and finite probability
evidence as `QuantileCurve`. Fitting uses typed specifications. Impacts use
typed input and output measurements and resolve built-in reference tables
through explicit model context. JavaScript loads the same numerical documents
in Node and browsers, and validates the shared scientific and data contracts.

The framework supports numerical and fitting format `1.0`, impact format
`2.0`, and typed measurement and context format `1.0`. Dataset schema `2.0`
and taxonomy schema `1.0` are shared with CRC-SDK. See the [Python guide](python.md)
and the [JavaScript guide](javascript.md) for runnable workflows. To upgrade existing code, follow the
[1.0 migration guide](migration-v1.md).

## Release contract

The package and artifact versions are declared in
[`release.json`](../python/crc_framework/contracts/api/release.json). The
framework Python package, Rust workspace, WASM package, and generated JavaScript
package use `1.3.0`. Each
artifact format has its own version in that ledger.
Changing a package version does not automatically increment every format.

Unshipped definitions are replaced in place. An earlier branch assigning a
number does not justify another major version or a transitional parser. The
public API has one declared surface and current artifact formats; old exports,
aliases, and wire layouts impose no preservation requirement.

The package version source is `[workspace.package].version` in root
[`Cargo.toml`](../Cargo.toml), which must match the ledger. All three Rust crates
inherit it; maturin derives the Python version, and the JS build derives the npm
version. Source `js/package.json` stays private and versionless; the build writes
the public manifest to ignored `js/dist/`.

Before a release, verify declarations and the installed package's actual public
surface:

```sh
.venv/bin/python tools/api_contracts/check.py
/path/to/wheel-venv/bin/python -I /path/to/repository/tools/api_contracts/check.py --runtime
```

The runtime check validates exports, signatures, enums, and Python/native
versions against the checkout. It also checks that the wheel contains the
current Python modules, stubs, and contract resources. Run the examples with
the same wheel:

```sh
/path/to/wheel-venv/bin/python -I /path/to/repository/tools/check_examples.py
```

The Python release workflow tests each wheel and also builds and tests a wheel
from the source distribution. The JavaScript workflow tests the packed tarball
with Node, TypeScript, Vite server-side rendering, and Chromium.
Both publishers require the shared `conformance.yaml` checks to pass on their
release tag. These checks exercise the installed Python package, native Rust
contracts, and WebAssembly package.

## Publishing

1. Set the one release number in the ledger and `Cargo.toml`. Refresh
   `Cargo.lock` with Cargo and review generated package versions. For a
   prerelease, the install commands in `README.md`, `js/README.md`, and
   `docs/javascript.md` use `--pre` and the npm prerelease channel; a final
   release uses the plain commands.
2. Build and verify the Python wheel and JavaScript package for that exact
   version, including their public runtime contracts.
3. Create the GitHub release from the tested commit using the exact Cargo tag,
   such as `v1.0.0`. Mark alpha, beta, or release-candidate packages as
   prereleases.
4. Check both **Package release** and **JavaScript WASM** workflow results.
   Publishing is independent, so one registry can succeed while another fails.

| Destination | Version | Release behavior |
| --- | --- | --- |
| Rust workspace | `1.3.0` | Versioned source; no crates.io publishing workflow is configured |
| PyPI `crc-framework` | `1.3.0` | `release.yaml` builds wheels and an sdist, attaches assets, and publishes to PyPI |
| npm `@climateriskcommons/crc-framework` | `1.3.0` (`latest` dist-tag) | `npm.yaml` publishes the tested generated package |

Use `v` plus the exact Cargo version for the tag. Cargo `1.0.0-alpha.1` maps to
Python `1.0.0a1`; the Python spelling is an output conversion, not another version
source. Stable packages use npm's `latest` channel; prereleases use their
corresponding channel. No hand-written npm version or CI-generated version commit
is required.

npm publishing uses GitHub OIDC with the `production` environment. The trusted
publisher authorizes organization `RiskThinking`, repository `crc-framework-rs`,
workflow `npm.yaml`, environment `production`, and direct `npm publish`. Python
publishing uses its separate workflow and the same environment.

Released tags remain fixed. An implementation fix after publication requires a
new release; rewriting an unshipped definition does not.
