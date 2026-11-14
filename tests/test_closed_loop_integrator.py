import numpy as np

from src.aircraft import AircraftParameters
from src.trim import solve_full_trim, full_trim_state
from src.integrator import integrate_aircraft_model, integrate_aircraft_closed_loop
from src.state import AircraftState
from src.linearization import aircraft_state_jacobian, aircraft_control_jacobian, aircraft_state_derivative
from src.controllers import roll_rate_controller

def test_closed_loop_integrator_constant_controls():
    
    aircraft = AircraftParameters()

    Va = 25.0
    altitude = 500.0

    trim_result = solve_full_trim(
        Va = Va,
        altitude = altitude,
        aircraft = aircraft
    )

    assert trim_result.success

    alpha, phi, delta_e, delta_a, delta_r, delta_t = (
        trim_result.x
    )

    trim_state = full_trim_state(
        Va = Va,
        altitude = altitude,
        alpha = alpha,
        phi = phi
    )

    # constant control law
    def control_law(t, state):
        return(
            delta_e,
            delta_a,
            delta_r,
            delta_t
        )
    
    t_eval = np.linspace(0.0, 2.0, 101)

    # existing open-loop integrator
    open_loop = integrate_aircraft_model(
        initial_state = trim_state,
        delta_e = delta_e,
        delta_a = delta_a,
        delta_r = delta_r,
        delta_t = delta_t,
        aircraft = aircraft,
        t_span = (0.0, 2.0),
        t_eval = t_eval
    )

    # new closed-loop integrator
    closed_loop = integrate_aircraft_closed_loop(
        initial_state = trim_state,
        control_law = control_law,
        aircraft = aircraft,
        t_span = (0.0, 2.0),
        t_eval = t_eval
    )

    assert open_loop.success
    assert closed_loop.success

    np.testing.assert_allclose(
        closed_loop.y,
        open_loop.y,
        rtol = 1e-5,
        atol = 1e-6
    )


def test_roll_rate_feedback_reduces_early_roll_rate_error():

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

    A = aircraft_state_jacobian(
        state=trim_state,
        delta_e=delta_e,
        delta_a=delta_a,
        delta_r=delta_r,
        delta_t=delta_t,
        aircraft=aircraft
    )

    B = aircraft_control_jacobian(
        state=trim_state,
        delta_e=delta_e,
        delta_a=delta_a,
        delta_r=delta_r,
        delta_t=delta_t,
        aircraft=aircraft
    )

    Kp = (A[9, 9] + 25.0) / B[9, 1]

    disturbed_array = trim_state.to_array().copy()
    disturbed_array[9] += np.deg2rad(5.0)

    disturbed_state = AircraftState.from_array(
        disturbed_array
    )

    def control_law(t, state):

        delta_a_command = roll_rate_controller(
            p_command=0.0,
            p_measured=state.p,
            delta_a_trim=delta_a,
            Kp=Kp
        )

        return (
            delta_e,
            delta_a_command,
            delta_r,
            delta_t
        )

    t_eval = np.linspace(0.0, 0.2, 101)

    open_loop = integrate_aircraft_model(
        initial_state=disturbed_state,
        delta_e=delta_e,
        delta_a=delta_a,
        delta_r=delta_r,
        delta_t=delta_t,
        aircraft=aircraft,
        t_span=(0.0, 0.2),
        t_eval=t_eval
    )

    closed_loop = integrate_aircraft_closed_loop(
        initial_state=disturbed_state,
        control_law=control_law,
        aircraft=aircraft,
        t_span=(0.0, 0.2),
        t_eval=t_eval
    )

    assert open_loop.success
    assert closed_loop.success

    # Both cases begin with the same positive roll rate.
    assert np.isclose(
        open_loop.y[9, 0],
        closed_loop.y[9, 0]
    )

    # Feedback should reduce the positive roll rate
    # more quickly during the initial response.
    #assert (
    #    closed_loop.y[9, -1]
    #    < open_loop.y[9, -1]
    #)

    p_command = 0.0

    open_loop_error = abs(
        p_command - open_loop.y[9, -1]
    )

    closed_loop_error = abs(
        p_command - closed_loop.y[9, -1]
    )

    assert closed_loop_error < open_loop_error


def test_roll_rate_feedback_increases_initial_damping():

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

    A = aircraft_state_jacobian(
        state=trim_state,
        delta_e=delta_e,
        delta_a=delta_a,
        delta_r=delta_r,
        delta_t=delta_t,
        aircraft=aircraft
    )

    B = aircraft_control_jacobian(
        state=trim_state,
        delta_e=delta_e,
        delta_a=delta_a,
        delta_r=delta_r,
        delta_t=delta_t,
        aircraft=aircraft
    )

    Kp = (A[9, 9] + 25.0) / B[9, 1]

    disturbed_array = trim_state.to_array().copy()
    disturbed_array[9] += np.deg2rad(5.0)

    disturbed_state = AircraftState.from_array(
        disturbed_array
    )

    delta_a_command = roll_rate_controller(
        p_command=0.0,
        p_measured=disturbed_state.p,
        delta_a_trim=delta_a,
        Kp=Kp
    )

    open_loop_derivative = aircraft_state_derivative(
        state=disturbed_state,
        delta_e=delta_e,
        delta_a=delta_a,
        delta_r=delta_r,
        delta_t=delta_t,
        aircraft=aircraft
    )

    closed_loop_derivative = aircraft_state_derivative(
        state=disturbed_state,
        delta_e=delta_e,
        delta_a=delta_a_command,
        delta_r=delta_r,
        delta_t=delta_t,
        aircraft=aircraft
    )

    # State index 9 is roll rate p.
    p_dot_open = open_loop_derivative[9]
    p_dot_closed = closed_loop_derivative[9]

    print(f"Open-loop p_dot: {p_dot_open:.6f}")
    print(f"Closed-loop p_dot: {p_dot_closed:.6f}")

    # Feedback should oppose the positive disturbance
    # with a more negative initial roll acceleration.
    assert p_dot_closed < p_dot_open



