import numpy as np

from src.controllers import roll_rate_controller

def test_roll_rate_controller_zero_error():

    delta_a_trim = np.deg2rad(0.3427)

    delta_a = roll_rate_controller(
        p_command = 0.0,
        p_measured = 0.0,
        delta_a_trim = delta_a_trim,
        Kp = 0.03
    )

    assert np.isclose(
        delta_a,
        delta_a_trim
    )

def test_roll_rate_controller_positive_error():

    delta_a_trim = 0.0

    delta_a = roll_rate_controller(
        p_command = np.deg2rad(5.0),
        p_measured = 0.0,
        delta_a_trim = delta_a_trim,
        Kp = 0.03
    )

    assert delta_a > 0.0


def test_roll_rate_controller_negative_error():

    delta_a = roll_rate_controller(
        p_command = 0.0,
        p_measured = np.deg2rad(5.0),
        delta_a_trim = 0.0,
        Kp = 0.03
    )

    assert delta_a < 0.0

def test_roll_rate_controller_saturation():

    delta_a = roll_rate_controller(
        p_command = np.deg2rad(1000.0),
        p_measured = 0.0,
        delta_a_trim = 0.0,
        Kp = 1.0,
        delta_a_limit = np.deg2rad(25.0)
    )

    assert np.isclose(
        delta_a,
        np.deg2rad(25.0)
    )

def test_roll_rate_gain_calculation():

    a_p = -21.2904
    b_p = 120.7042

    desired_pole = -25.0

    Kp = (
        a_p - desired_pole
    ) / b_p

    closed_loop_pole = (
        a_p - b_p * Kp
    )

    assert np.isclose(
        closed_loop_pole,
        desired_pole
    )

    assert Kp > 0.0



