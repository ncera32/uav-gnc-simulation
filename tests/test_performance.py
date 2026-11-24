import numpy as np
import pytest

from src.performance import step_response_metrics


def test_performance_first_order_response():

    t = np.linspace(0.0, 10.0, 10001)

    tau = 1.0

    response = 1.0 - np.exp(-t / tau)

    metrics = step_response_metrics(
        t=t,
        response=response,
        initial_value=0.0,
        target_value=1.0,
        step_time=0.0
    )

    # Analytical first-order rise time
    expected_rise_time = tau * np.log(9.0)

    # Analytical 2% settling time
    expected_settling_time = -tau * np.log(0.02)

    # Analytical finite-duration IAE
    expected_iae = tau * (
        1.0 - np.exp(-10.0 / tau)
    )

    assert np.isclose(
        metrics["rise_time"],
        expected_rise_time,
        atol=0.002
    )

    assert np.isclose(
        metrics["settling_time"],
        expected_settling_time,
        atol=0.002
    )

    assert np.isclose(
        metrics["iae"],
        expected_iae,
        atol=1e-6
    )

    assert metrics["overshoot"] == 0.0


def test_performance_overshoot():

    t = np.array([
        0.0, 1.0, 2.0, 3.0, 4.0
    ])

    response = np.array([
        0.0, 0.5, 1.2, 1.05, 1.0
    ])

    metrics = step_response_metrics(
        t=t,
        response=response,
        initial_value=0.0,
        target_value=1.0,
        step_time=0.0
    )

    assert np.isclose(
        metrics["overshoot"],
        0.2
    )

    assert np.isclose(
        metrics["overshoot_percent"],
        20.0
    )

    assert np.isclose(
        metrics["settling_time"],
        4.0
    )


def test_performance_unsettled_response():

    t = np.linspace(0.0, 10.0, 1001)

    response = 0.8 * (
        1.0 - np.exp(-t)
    )

    metrics = step_response_metrics(
        t=t,
        response=response,
        initial_value=0.0,
        target_value=1.0,
        step_time=0.0
    )

    # Persistent tracking error prevents settling
    assert np.isnan(
        metrics["settling_time"]
    )

    # Response never reaches 90% of target
    assert np.isnan(
        metrics["rise_time"]
    )


def test_performance_negative_step():

    t = np.linspace(0.0, 10.0, 10001)

    response = -10.0 * (
        1.0 - np.exp(-t)
    )

    metrics = step_response_metrics(
        t=t,
        response=response,
        initial_value=0.0,
        target_value=-10.0,
        step_time=0.0
    )

    assert np.isclose(
        metrics["rise_time"],
        np.log(9.0),
        atol=0.002
    )

    assert np.isclose(
        metrics["settling_time"],
        -np.log(0.02),
        atol=0.002
    )

    assert metrics["overshoot"] == 0.0


def test_performance_zero_step():

    t = np.linspace(0.0, 10.0, 101)

    response = np.zeros_like(t)

    with pytest.raises(ValueError):

        step_response_metrics(
            t=t,
            response=response,
            initial_value=0.0,
            target_value=0.0,
            step_time=0.0
        )
