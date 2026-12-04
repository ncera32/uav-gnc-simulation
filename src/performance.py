import numpy as np
from scipy.integrate import trapezoid


def step_response_metrics(
    t,
    response,
    initial_value,
    target_value,
    step_time,
    settling_fraction=0.02
):
    """
    Calculate step-response performance metrics.

    All response values must use consistent units.

    Rise time and settling time are measured in seconds.
    Overshoot and tracking error use response units.
    IAE uses response units multiplied by seconds.
    """

    t = np.asarray(t)
    response = np.asarray(response)

    # Input validation
    if t.ndim != 1 or response.ndim != 1:
        raise ValueError(
            "Time and response must be 1-D arrays."
        )

    if len(t) != len(response):
        raise ValueError(
            "Time and response lengths must match."
        )

    if not np.all(np.isfinite(t)):
        raise ValueError("Time must be finite.")

    if not np.all(np.isfinite(response)):
        raise ValueError("Response must be finite.")

    if np.any(np.diff(t) <= 0.0):
        raise ValueError(
            "Time must be strictly increasing."
        )

    if settling_fraction <= 0.0:
        raise ValueError(
            "Settling fraction must be positive."
        )

    # Isolate post-step response
    mask = t >= step_time

    t_post = t[mask] - step_time
    response_post = response[mask]

    if len(t_post) < 2:
        raise ValueError(
            "Insufficient post-step samples."
        )

    # Step amplitude and direction
    step_amplitude = target_value - initial_value

    if np.isclose(step_amplitude, 0.0):
        raise ValueError(
            "Step amplitude must be nonzero."
        )

    # Normalize response to handle positive
    # and negative step commands
    normalized_response = (
        (response_post - initial_value)
        / step_amplitude
    )

    # Tracking error
    error = target_value - response_post

    final_error = error[-1]

    # Integrated absolute error
    iae = trapezoid(
        np.abs(error),
        t_post
    )

    # Overshoot
    overshoot_fraction = max(
        0.0,
        np.max(normalized_response) - 1.0
    )

    overshoot = (
        overshoot_fraction
        * abs(step_amplitude)
    )

    overshoot_percent = (
        100.0 * overshoot_fraction
    )

    # Rise time: 10% to 90%
    indices_10 = np.where(
        normalized_response >= 0.10
    )[0]

    indices_90 = np.where(
        normalized_response >= 0.90
    )[0]

    if len(indices_10) > 0 and len(indices_90) > 0:

        t_10 = t_post[indices_10[0]]
        t_90 = t_post[indices_90[0]]

        rise_time = t_90 - t_10

    else:
        rise_time = np.nan

    # Settling tolerance
    settling_tolerance = (
        settling_fraction
        * abs(step_amplitude)
    )

    outside_band = np.where(
        np.abs(error) > settling_tolerance
    )[0]

    # Settling time
    if len(outside_band) == 0:

        settling_time = t_post[0]

    elif outside_band[-1] == len(t_post) - 1:

        # Response has not settled
        # within the simulation duration
        settling_time = np.nan

    else:

        settling_index = outside_band[-1] + 1

        settling_time = t_post[settling_index]

    return {
        "final_error": float(final_error),
        "iae": float(iae),
        "overshoot": float(overshoot),
        "overshoot_percent": float(
            overshoot_percent
        ),
        "rise_time": float(rise_time),
        "settling_time": float(settling_time),
        "settling_tolerance": float(
            settling_tolerance
        )
    }
