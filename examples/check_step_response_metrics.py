import numpy as np

from src.performance import step_response_metrics


def main():

    t = np.arange(
        0.0,
        20.01,
        0.01
    )

    step_time = 1.0

    # Synthetic first-order step response
    response_positive = np.where(
        t < step_time,
        0.0,
        10.0 * (
            1.0
            - np.exp(
                -np.maximum(t - step_time, 0.0)
            )
        )
    )

    # Mirror the response for a negative step
    response_negative = -response_positive

    positive_metrics = step_response_metrics(
        t=t,
        response=response_positive,
        initial_value=0.0,
        target_value=10.0,
        step_time=step_time
    )

    negative_metrics = step_response_metrics(
        t=t,
        response=response_negative,
        initial_value=0.0,
        target_value=-10.0,
        step_time=step_time
    )

    print("\nPositive step metrics:")
    print(positive_metrics)

    print("\nNegative step metrics:")
    print(negative_metrics)

    for metric in [
        "iae",
        "overshoot_percent",
        "rise_time",
        "settling_time"
    ]:

        np.testing.assert_allclose(
            positive_metrics[metric],
            negative_metrics[metric],
            rtol=1e-8,
            atol=1e-10
        )

    np.testing.assert_allclose(
        positive_metrics["final_error"],
        -negative_metrics["final_error"],
        rtol=1e-8,
        atol=1e-10
    )

    print(
        "\nPositive and negative step metrics agree."
    )

    # --------------------------------------------------
    # Test 2: Overshooting step responses
    # --------------------------------------------------

    print("\nTesting overshooting responses.")

    tau = np.maximum(t - step_time, 0.0)

    response_positive = 10.0 * (
        1.0
        - np.exp(-0.5 * tau) * np.cos(2.0 * tau)
    )

    response_negative = -response_positive

    positive_metrics = step_response_metrics(
        t=t,
        response=response_positive,
        initial_value=0.0,
        target_value=10.0,
        step_time=step_time
    )

    negative_metrics = step_response_metrics(
        t=t,
        response=response_negative,
        initial_value=0.0,
        target_value=-10.0,
        step_time=step_time
    )

    print("\nPositive overshooting response:")
    print(positive_metrics)

    print("\nNegative overshooting response:")
    print(negative_metrics)

    for metric in [
        "iae",
        "overshoot",
        "overshoot_percent",
        "rise_time",
        "settling_time"
    ]:

        np.testing.assert_allclose(
            positive_metrics[metric],
            negative_metrics[metric],
            rtol=1e-8,
            atol=1e-10
        )

    assert positive_metrics["overshoot"] > 0.0

    assert negative_metrics["overshoot"] > 0.0

    assert np.isfinite(
        positive_metrics["settling_time"]
    )

    assert np.isfinite(
        negative_metrics["settling_time"]
    )

    print(
        "\nOvershooting step metrics agree."
    )

    # --------------------------------------------------
    # Test 3: Responses that never settle
    # --------------------------------------------------

    print("\nTesting non-settling responses.")

    response_positive = 8.0 * (
        1.0 - np.exp(-tau)
    )

    response_negative = -response_positive

    positive_metrics = step_response_metrics(
        t=t,
        response=response_positive,
        initial_value=0.0,
        target_value=10.0,
        step_time=step_time
    )

    negative_metrics = step_response_metrics(
        t=t,
        response=response_negative,
        initial_value=0.0,
        target_value=-10.0,
        step_time=step_time
    )

    print("\nPositive non-settling response:")
    print(positive_metrics)

    print("\nNegative non-settling response:")
    print(negative_metrics)

    assert not np.isfinite(
        positive_metrics["settling_time"]
    )

    assert not np.isfinite(
        negative_metrics["settling_time"]
    )

    assert not np.isfinite(
        positive_metrics["rise_time"]
    )

    assert not np.isfinite(
        negative_metrics["rise_time"]
    )

    np.testing.assert_allclose(
        positive_metrics["final_error"],
        2.0,
        atol=1e-6
    )

    np.testing.assert_allclose(
        negative_metrics["final_error"],
        -2.0,
        atol=1e-6
    )

    print(
        "\nNon-settling responses correctly identified."
    )

    print(
        "\nAll step-response metric checks passed."
    )


if __name__ == "__main__":
    main()