import numpy as np

from src.aircraft import AircraftParameters
from src.trim import solve_full_trim, full_trim_state
from src.linearization import aircraft_state_jacobian
from src.stability import calculate_eigenmodes, extract_state_subsystem
from src.integrator import integrate_aircraft_model
from src.state import AircraftState


def test_spiral_eigenvector_disturbance():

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
        state = trim_state,
        delta_e = delta_e,
        delta_a = delta_a,
        delta_r = delta_r,
        delta_t = delta_t,
        aircraft = aircraft
    )

    lateral_indices = [4, 9, 11, 6]

    A_lateral = extract_state_subsystem(
        A,
        lateral_indices
    )

    eigenvalues, eigenvectors = calculate_eigenmodes(
        A_lateral
    )

    spiral_index = np.argmax(eigenvalues.real)

    spiral_eigenvalue = eigenvalues[spiral_index]

    spiral_eigenvector = np.real(
        eigenvectors[:, spiral_index]
    )

    initial_bank_disturbance = np.deg2rad(0.1)

    lateral_disturbance = (
        initial_bank_disturbance
        * spiral_eigenvector
        / spiral_eigenvector[3]
    )

    # verify bank-angle disturbance
    assert np.isclose(
        lateral_disturbance[3],
        initial_bank_disturbance
    )

    # verify eigenvector relationship
    np.testing.assert_allclose(
        A_lateral @ lateral_disturbance,
        spiral_eigenvalue.real * lateral_disturbance,
        rtol=1e-6,
        atol=1e-8
    )

    assert spiral_eigenvalue.real > 0
    assert abs(spiral_eigenvalue.imag) < 1e-8

    t_eval = np.linspace(0.0, 30.0, 301)

    baseline = integrate_aircraft_model(
        initial_state=trim_state,
        delta_e=delta_e,
        delta_a=delta_a,
        delta_r=delta_r,
        delta_t=delta_t,
        aircraft=aircraft,
        t_span=(0.0, 30.0),
        t_eval=t_eval
    )

    disturbed_state_array = trim_state.to_array().copy()

    disturbed_state_array[lateral_indices] += (
        lateral_disturbance
    )

    disturbed_state = AircraftState.from_array(
        disturbed_state_array
    )

    disturbed = integrate_aircraft_model(
        initial_state=disturbed_state,
        delta_e=delta_e,
        delta_a=delta_a,
        delta_r=delta_r,
        delta_t=delta_t,
        aircraft=aircraft,
        t_span=(0.0, 30.0),
        t_eval=t_eval
    )

    assert baseline.success
    assert disturbed.success

    final_bank_deviation = (
        disturbed.y[6, -1] - baseline.y[6, -1]
    )

    predicted_final = (
        np.deg2rad(0.1)
        * np.exp(spiral_eigenvalue.real * 30.0)
    )

    assert final_bank_deviation > np.deg2rad(0.1)

    np.testing.assert_allclose(
        final_bank_deviation,
        predicted_final,
        rtol=0.02,
        atol=1e-5
    )

