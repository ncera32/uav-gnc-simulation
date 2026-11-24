import numpy as np

from src.aircraft import AircraftParameters
from src.state import AircraftState
from src.trim import solve_full_trim, full_trim_state
from src.integrator import (
    integrate_aircraft_model,
    integrate_aircraft_with_controller_state
)


def setup_trimmed_aircraft():
    """
    Create a trimmed aircraft at 25 m/s and 500 m altitude.

    Returns
    -------
    aircraft : AircraftParameters
    trim_state : AircraftState
    trim_controls : tuple
        (delta_e, delta_a, delta_r, delta_t)
    """

    aircraft = AircraftParameters()

    Va = 25.0
    altitude = 500.0

    trim_result = solve_full_trim(
        Va=Va,
        altitude=altitude,
        aircraft=aircraft
    )

    assert trim_result.success

    alpha, phi, delta_e, delta_a, delta_r, delta_t = (
        trim_result.x
    )

    trim_state = full_trim_state(
        Va=Va,
        altitude=altitude,
        alpha=alpha,
        phi=phi
    )

    trim_controls = (
        delta_e,
        delta_a,
        delta_r,
        delta_t
    )

    return aircraft, trim_state, trim_controls


def test_augmented_integrator_constant_controls():
    """
    With eta_dot = 0, the first 12 states should
    match the original constant-control integrator.
    """

    aircraft, trim_state, trim_controls = (
        setup_trimmed_aircraft()
    )

    delta_e, delta_a, delta_r, delta_t = trim_controls

    initial_integral_error = 0.15

    def control_law(t, state, integral_error):

        return (
            delta_e,
            delta_a,
            delta_r,
            delta_t,
            0.0
        )

    t_eval = np.linspace(0.0, 5.0, 101)

    original_solution = integrate_aircraft_model(
        initial_state=trim_state,
        delta_e=delta_e,
        delta_a=delta_a,
        delta_r=delta_r,
        delta_t=delta_t,
        aircraft=aircraft,
        t_span=(0.0, 5.0),
        t_eval=t_eval
    )

    augmented_solution = (
        integrate_aircraft_with_controller_state(
            initial_state=trim_state,
            initial_integral_error=initial_integral_error,
            control_law=control_law,
            aircraft=aircraft,
            t_span=(0.0, 5.0),
            t_eval=t_eval
        )
    )

    assert original_solution.success
    assert augmented_solution.success

    # Confirm that the augmented solution has 13 states.
    assert augmented_solution.y.shape == (
        13,
        len(t_eval)
    )

    # Aircraft states should match the original integrator.
    np.testing.assert_allclose(
        augmented_solution.y[:12, :],
        original_solution.y,
        rtol=1e-5,
        atol=1e-6
    )

    # The integral state should remain constant.
    np.testing.assert_allclose(
        augmented_solution.y[12, :],
        initial_integral_error,
        rtol=0.0,
        atol=1e-10
    )


def test_augmented_integrator_integral_state():
    """
    Verify that the integral state evolves correctly
    when eta_dot is a known constant.
    """

    aircraft, trim_state, trim_controls = (
        setup_trimmed_aircraft()
    )

    delta_e, delta_a, delta_r, delta_t = trim_controls

    initial_integral_error = 0.0
    eta_dot_command = 0.05

    def control_law(t, state, integral_error):

        return (
            delta_e,
            delta_a,
            delta_r,
            delta_t,
            eta_dot_command
        )

    t_eval = np.linspace(0.0, 10.0, 101)

    solution = integrate_aircraft_with_controller_state(
        initial_state=trim_state,
        initial_integral_error=initial_integral_error,
        control_law=control_law,
        aircraft=aircraft,
        t_span=(0.0, 10.0),
        t_eval=t_eval
    )

    assert solution.success

    # Analytical solution:
    # eta(t) = eta(0) + eta_dot * t

    expected_eta = (
        initial_integral_error
        + eta_dot_command * solution.t
    )

    np.testing.assert_allclose(
        solution.y[12, :],
        expected_eta,
        rtol=1e-8,
        atol=1e-10
    )

    # Check the final value explicitly.
    assert np.isclose(
        solution.y[12, -1],
        0.5,
        atol=1e-8
    )


def test_augmented_integrator_controller_feedback():
    """
    Verify that the control law receives the
    evolving integral state and can use it to
    influence the aircraft dynamics.
    """

    aircraft, trim_state, trim_controls = (
        setup_trimmed_aircraft()
    )

    delta_e, delta_a, delta_r, delta_t = trim_controls

    initial_integral_error = 0.0

    Ki = 0.1
    eta_dot_command = 0.05

    def control_law(t, state, integral_error):

        # Integral state changes the aileron command.
        delta_a_command = (
            delta_a + Ki * integral_error
        )

        return (
            delta_e,
            delta_a_command,
            delta_r,
            delta_t,
            eta_dot_command
        )

    t_eval = np.linspace(0.0, 1.0, 101)

    solution = integrate_aircraft_with_controller_state(
        initial_state=trim_state,
        initial_integral_error=initial_integral_error,
        control_law=control_law,
        aircraft=aircraft,
        t_span=(0.0, 1.0),
        t_eval=t_eval
    )

    assert solution.success

    # The integral state should increase.
    assert solution.y[12, -1] > 0.0

    # Verify the expected final integral state.
    np.testing.assert_allclose(
        solution.y[12, -1],
        0.05,
        rtol=1e-8,
        atol=1e-10
    )

    # Positive aileron effectiveness should produce
    # a positive roll-rate response relative to trim.
    assert solution.y[9, -1] > trim_state.p


