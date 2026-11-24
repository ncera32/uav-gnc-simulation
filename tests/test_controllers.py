import numpy as np

from src.controllers import roll_rate_controller, roll_attitude_controller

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


def test_roll_attitude_controller_zero_error():

    p_command = roll_attitude_controller(
        phi_command = np.deg2rad(10.0),
        phi_measured = np.deg2rad(10.0),
        K_phi = 1.0
    )

    assert np.isclose(p_command, 0.0)

def test_roll_attitude_controller_positive_error():

    p_command = roll_attitude_controller(
        phi_command = np.deg2rad(10.0),
        phi_measured = 0.0,
        K_phi = 1.0
    )

    assert np.isclose(
        p_command,
        np.deg2rad(10.0)
    )

def test_roll_attitude_controller_negative_error():

    p_command = roll_attitude_controller(
        phi_command = np.deg2rad(-10.0),
        phi_measured = 0.0,
        K_phi = 1.0
    )

    assert np.isclose(
        p_command,
        np.deg2rad(-10.0)
    )

def test_roll_attitude_controller_saturation():

    p_command = roll_attitude_controller(
        phi_command = np.deg2rad(45.0),
        phi_measured = 0.0,
        K_phi = 1.0,
        p_limit = np.deg2rad(20.0)
    )

    assert np.isclose(
        p_command,
        np.deg2rad(20.0)
    )

# When measured roll rate equals commanded roll rate, the feedback error is zero.
# The controller should still produce the feedforward aileron deflection
def test_roll_rate_feedforward_contribution():

    p_command = np.deg2rad(10.0)

    Kff = 0.17638

    delta_a = roll_rate_controller(
        p_command=p_command,
        p_measured=p_command,
        delta_a_trim=0.0,
        Kp=0.03,
        Kff=Kff
    )

    expected = Kff * p_command

    assert np.isclose(
        delta_a,
        expected
    )

# This verifies that the controller preserves the trimmed equilibrium for a zero-roll-rate command.
def test_roll_rate_feedforward_zero_command():

    delta_a_trim = np.deg2rad(0.3427)

    delta_a = roll_rate_controller(
        p_command=0.0,
        p_measured=0.0,
        delta_a_trim=delta_a_trim,
        Kp=0.03,
        Kff=0.17638
    )

    assert np.isclose(
        delta_a,
        delta_a_trim
    )

def test_roll_rate_feedforward_saturation():

    delta_a = roll_rate_controller(
        p_command=np.deg2rad(100.0),
        p_measured=0.0,
        delta_a_trim=0.0,
        Kp=0.03,
        Kff=0.5,
        delta_a_limit=np.deg2rad(25.0)
    )

    assert np.isclose(
        delta_a,
        np.deg2rad(25.0)
    )

def test_roll_attitude_compensation_disabled():

    p_command = roll_attitude_controller(
        phi_command=np.deg2rad(10.0),
        phi_measured=0.0,
        K_phi=1.0,
        theta=np.deg2rad(10.0),
        q=np.deg2rad(2.0),
        r=np.deg2rad(4.0),
        kinematic_compensation=False
    )

    assert np.isclose(
        p_command,
        np.deg2rad(10.0)
    )

def test_roll_attitude_kinematic_compensation():

    phi = np.deg2rad(10.0)
    theta = np.deg2rad(5.0)

    q = np.deg2rad(1.0)
    r = np.deg2rad(4.0)

    p_command = roll_attitude_controller(
        phi_command=phi,
        phi_measured=phi,
        K_phi=1.0,
        theta=theta,
        q=q,
        r=r,
        kinematic_compensation=True
    )

    expected = -np.tan(theta) * (
        q * np.sin(phi)
        + r * np.cos(phi)
    )

def test_roll_attitude_compensation_zero_pitch():

    p_command = roll_attitude_controller(
        phi_command=np.deg2rad(10.0),
        phi_measured=0.0,
        K_phi=1.0,
        theta=0.0,
        q=np.deg2rad(2.0),
        r=np.deg2rad(4.0),
        kinematic_compensation=True
    )

    assert np.isclose(
        p_command,
        np.deg2rad(10.0)
    )


def test_roll_attitude_integral_action():

    p_command = roll_attitude_controller(
        phi_command=np.deg2rad(10.0),
        phi_measured=np.deg2rad(10.0),
        K_phi=1.0,
        Ki=0.2,
        integral_error=np.deg2rad(5.0)
    )

    expected = (
        0.2 * np.deg2rad(5.0)
    )

    assert np.isclose(
        p_command,
        expected
    )

def test_roll_attitude_zero_integral_gain():

    p_command = roll_attitude_controller(
        phi_command=np.deg2rad(10.0),
        phi_measured=np.deg2rad(2.0),
        K_phi=1.0,
        Ki=0.0,
        integral_error=np.deg2rad(20.0)
    )

    assert np.isclose(
        p_command,
        np.deg2rad(8.0)
    )

def test_roll_attitude_integral_saturation():

    p_command = roll_attitude_controller(
        phi_command=np.deg2rad(10.0),
        phi_measured=0.0,
        K_phi=1.0,
        Ki=1.0,
        integral_error=np.deg2rad(50.0),
        p_limit=np.deg2rad(20.0)
    )

    assert np.isclose(
        p_command,
        np.deg2rad(20.0)
    )







