"""Secondary damage uncertainty and the primary ranks behind each loss."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from crc_framework import (
    AnnualLossSpec,
    InsuredInterest,
    PerilDependence,
    QuantileCurve,
    SecondaryUncertainty,
    SecondaryUncertaintyKind,
    simulate_annual_losses,
    simulate_separate_peril_losses,
)


def _interest(
    id: str, longitude: float = 0.0, damage: tuple[float, float] = (0.0, 1.0)
) -> InsuredInterest:
    return InsuredInterest(
        id,
        longitude=longitude,
        latitude=0,
        total_insured_value=1,
        damage_curve=QuantileCurve([0, 1], list(damage)),
    )


def test_named_constructors_validate_and_round_trip() -> None:
    beta = SecondaryUncertainty.beta(0.3)
    lognormal = SecondaryUncertainty.lognormal(0.3)
    assert (beta.kind, beta.cv, beta.sigma, beta.upper) == (
        SecondaryUncertaintyKind.BETA,
        0.3,
        None,
        None,
    )
    assert (lognormal.kind, lognormal.cv, lognormal.sigma, lognormal.upper) == (
        SecondaryUncertaintyKind.LOGNORMAL,
        None,
        0.3,
        1.0,
    )
    assert beta.to_json() == '{"cv":0.3,"kind":"beta"}'
    capped = SecondaryUncertainty.lognormal(0.5, upper=0.8)
    assert capped.to_json() == '{"kind":"lognormal","sigma":0.5,"upper":0.8}'
    for model in (beta, lognormal, capped, SecondaryUncertainty.beta(0)):
        assert SecondaryUncertainty.from_json(model.to_json()) == model
    assert hash(beta) == hash(SecondaryUncertainty.beta(0.3))
    assert beta != SecondaryUncertainty.beta(0.4)

    with pytest.raises(TypeError, match="named constructor"):
        SecondaryUncertainty()
    with pytest.raises(ValueError, match="cv"):
        SecondaryUncertainty.beta(-0.1)
    with pytest.raises(ValueError, match="finite"):
        SecondaryUncertainty.beta(float("inf"))
    with pytest.raises(ValueError, match="sigma"):
        SecondaryUncertainty.lognormal(-1)
    for upper in (0, 1.5):
        with pytest.raises(ValueError, match="upper"):
            SecondaryUncertainty.lognormal(0.3, upper=upper)
    with pytest.raises(TypeError, match="real number"):
        SecondaryUncertainty.beta(True)  # type: ignore[arg-type]
    for text in (
        '{"kind":"gamma","cv":0.3}',
        '{"kind":"beta","cv":0.3,"upper":1}',
        '{"kind":"lognormal","sigma":0.3}',
    ):
        with pytest.raises(ValueError):
            SecondaryUncertainty.from_json(text)


def test_spec_defaults_to_the_reference_beta_and_rejects_other_types() -> None:
    assert AnnualLossSpec().secondary_uncertainty == SecondaryUncertainty.beta(0.3)
    spec = AnnualLossSpec(secondary_uncertainty=SecondaryUncertainty.lognormal(0.3))
    assert replace(spec, trials=5).secondary_uncertainty == spec.secondary_uncertainty
    assert spec != AnnualLossSpec()
    with pytest.raises(TypeError, match="SecondaryUncertainty"):
        AnnualLossSpec(secondary_uncertainty=0.3)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "model",
    [SecondaryUncertainty.beta(0.3), SecondaryUncertainty.lognormal(0.3, upper=0.9)],
)
def test_standalone_draws_match_the_simulator_secondary_stream(
    model: SecondaryUncertainty,
) -> None:
    # A flat damage curve fixes the mean damage ratio, so a one-interest
    # book's losses are its secondary draws in trial order.
    book = [_interest("site", damage=(0.4, 0.4))]
    spec = AnnualLossSpec(trials=300, secondary_uncertainty=model)
    run = simulate_annual_losses(book, spec=spec, secondary_stream=4)
    draws = model.sample(np.full(300, 0.4), seed=spec.seed, stream=4)
    np.testing.assert_array_equal(run.totals, draws)
    assert not draws.flags.writeable
    assert model.sample([[0.4, 0.0]], seed=1).shape == (1, 2)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        model.sample([1.2], seed=1)
    with pytest.raises(ValueError, match="seed"):
        model.sample([0.4], seed=-1)


@pytest.mark.parametrize(
    "model",
    [SecondaryUncertainty.beta(0.3), SecondaryUncertainty.lognormal(0.3, upper=0.9)],
)
def test_standalone_draws_replay_each_peril_of_a_separate_peril_run(
    model: SecondaryUncertainty,
) -> None:
    # Each peril draws from its own secondary stream, keyed by its name.
    book = [_interest("site", damage=(0.4, 0.4))]
    spec = AnnualLossSpec(trials=300, secondary_uncertainty=model)
    run = simulate_separate_peril_losses(
        {"wind": book, "flood": book},
        dependence=PerilDependence.independent(),
        spec=spec,
        secondary_stream=4,
        include_components=True,
    )
    assert run.components is not None
    for peril in run.perils:
        draws = model.sample(np.full(300, 0.4), seed=spec.seed, stream=4, peril=peril)
        np.testing.assert_array_equal(run.components[peril], draws)
    single = model.sample(np.full(300, 0.4), seed=spec.seed, stream=4)
    assert not np.array_equal(run.components["wind"], single)
    with pytest.raises(ValueError, match="peril names"):
        model.sample([0.4], seed=1, peril=" wind")
    with pytest.raises(TypeError, match="peril"):
        model.sample([0.4], seed=1, peril=1)  # type: ignore[arg-type]


def test_lognormal_damage_keeps_the_mean_below_the_cap_and_caps_above_it() -> None:
    lognormal = SecondaryUncertainty.lognormal(0.3)
    draws = lognormal.sample(np.full(40_000, 0.02), seed=3)
    assert draws.mean() == pytest.approx(0.02, rel=0.01)
    assert np.log(draws / 0.02).std() == pytest.approx(0.3, rel=0.02)
    capped = SecondaryUncertainty.lognormal(0.8, upper=0.7).sample(
        np.full(5_000, 0.6), seed=3
    )
    assert capped.max() == 0.7
    assert capped.mean() < 0.6


def test_single_peril_ranks_follow_sorted_interests_and_drive_the_losses() -> None:
    book = [_interest("b", 0.5), _interest("a", damage=(0.2, 0.6))]
    spec = AnnualLossSpec(trials=200, secondary_uncertainty=SecondaryUncertainty.beta(0))
    run = simulate_annual_losses(book, spec=spec, include_ranks=True)
    assert run.interest_ids == ("a", "b")
    assert run.primary_ranks is not None and run.primary_ranks.shape == (200, 2)
    assert not run.primary_ranks.flags.writeable
    ranks = run.primary_ranks
    assert ((ranks > 0) & (ranks < 1)).all()
    np.testing.assert_allclose(run.totals, 0.2 + 0.4 * ranks[:, 0] + ranks[:, 1])

    noisy = simulate_annual_losses(
        book[::-1],
        spec=replace(spec, secondary_uncertainty=SecondaryUncertainty.lognormal(0.3)),
        include_ranks=True,
        secondary_stream=9,
        block_size=7,
    )
    np.testing.assert_array_equal(noisy.primary_ranks, ranks)
    without = simulate_annual_losses(book, spec=spec)
    assert without.primary_ranks is None and without.interest_ids == ("a", "b")
    with pytest.raises(TypeError, match="include_ranks"):
        simulate_annual_losses(book, include_ranks=1)  # type: ignore[arg-type]


def test_separate_peril_ranks_have_a_peril_axis_in_sorted_order() -> None:
    book = [_interest("north"), _interest("south", 0.2)]
    spec = AnnualLossSpec(trials=50, secondary_uncertainty=SecondaryUncertainty.beta(0))
    run = simulate_separate_peril_losses(
        {"wind": book, "flood": book},
        dependence=PerilDependence.independent(),
        spec=spec,
        include_components=True,
        include_ranks=True,
    )
    assert run.perils == ("flood", "wind")
    assert run.interest_ids == ("north", "south")
    assert run.primary_ranks is not None and run.primary_ranks.shape == (50, 2, 2)
    assert run.components is not None
    for position, peril in enumerate(run.perils):
        np.testing.assert_allclose(
            run.components[peril], run.primary_ranks[:, position, :].sum(axis=1)
        )


def test_rank_output_counts_toward_the_memory_limit() -> None:
    book = [_interest(str(index), index * 0.01) for index in range(20)]
    spec = AnnualLossSpec(trials=2_000, peak_correlation=0)
    limit = 600_000
    simulate_annual_losses(book, spec=spec, memory_limit=limit)
    with pytest.raises(ValueError, match="memory_limit"):
        simulate_annual_losses(book, spec=spec, memory_limit=limit, include_ranks=True)
