import numpy as np

from src.linearization import numerical_jacobian, aircraft_state_jacobian, aircraft_control_jacobian, roll_kinematic_compensation_jacobian, roll_attitude_pi_closed_loop_matrix, roll_attitude_closed_loop_matrix
from src.aircraft import AircraftParameters
from src.trim import solve_full_trim, full_trim_state
from src.state import AircraftState

def test_numerical_jacobian():

    def example_function(x):

        return np.array([
            x[0]**2 + 3.0*x[1],
            np.sin(x[0]) + x[1]**2
        ])
    
    x = np.array([2.0, 1.0])

    step_sizes = np.array([
        1e-5,
        1e-5
    ])

    jacobian = numerical_jacobian(
        function = example_function,
        x = x,
        step_sizes = step_sizes
    )

    expected_jacobian = np.array([
        [4.0, 3.0],
        [np.cos(2.0), 2.0]
    ])

    np.testing.assert_allclose(
        jacobian,
        expected_jacobian,
        rtol = 1e-6,
        atol = 1e-8
    )

# confirms Jacobian can be evaluated at trim condition and produce a 12x12 matrix 
def test_aircraft_state_jacobian():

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

    A = aircraft_state_jacobian(
        state = trim_state,
        delta_e = delta_e,
        delta_a = delta_a,
        delta_r = delta_r,
        delta_t = delta_t,
        aircraft = aircraft
    )

    assert A.shape == (12, 12)

    assert np.all(np.isfinite(A))

    np.testing.assert_allclose(
        A[:, 0:2],
        0.0,
        atol = 1e-10
    )

    np.testing.assert_allclose(
        A[0, 3],
        np.cos(trim_state.theta),
        atol = 1e-6
    )

def test_aircrat_jacobian_step_size_sensitivity():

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

    base_steps = np.array([
        1e-3, 1e-3, 1e-3,
        1e-4, 1e-4, 1e-4,
        1e-5, 1e-5, 1e-5,
        1e-5, 1e-5, 1e-5
    ])

    def calculate_A(steps):
        return aircraft_state_jacobian(
            state = trim_state,
            delta_e = delta_e,
            delta_a = delta_a,
            delta_r = delta_r,
            delta_t = delta_t,
            aircraft = aircraft,
            step_sizes = steps
        )
    
    A_small = calculate_A(0.5 * base_steps)
    A_base = calculate_A(base_steps)
    A_large = calculate_A(2.0 * base_steps)

    np.testing.assert_allclose(
        A_small,
        A_base,
        rtol = 1e-4,
        atol = 1e-6
    )

    np.testing.assert_allclose(
        A_large,
        A_base,
        rtol = 1e-4,
        atol = 1e-6
    )

    # format arrays for easier inspection
    np.set_printoptions(
        precision = 6,
        suppress = True,
        linewidth = 160
    )

    # TAKING PRINT OUT TO KEEP TEST OUTPUTS CLEAN!!!!

    #print("\n--- State Jacobian: Small Step Size (0.5h) ---")
    #print(A_small)

    #print("\n--- State Jacobian: Base Step Size (h) ---")
    #print(A_base)

    #print("\n--- State Jacobian: Large Step Size (2h) ---")
    #print(A_large)

    # Calculate elementwise differences
    #differences_small = A_small - A_base
    #differences_large = A_large - A_base

    #print("\n--- Difference: Small vs Base ---")
    #print(differences_small)
    #print(
    #    np.array2string(
    #        differences_small,
    #        formatter = {"float_kind": lambda x: f"{x:.3e}"}
    #    )
    #)

    #print("\n--- Difference: Large vs Base ---")
    #print(differences_large)
    #print(
    #    np.array2string(
    #        differences_large,
    #        formatter = {"float_kind": lambda x: f"{x:.3e}"}
    #    )
   #)

    # Quantify the larget difference
    #print("\n--- Maximum Abosulte Differences ---")
    #print(
    #    f"Small vs Base: "
    #    f"{np.max(np.abs(differences_small)):.6e}"
    #)

    #print(
    #    f"Large vs Base: "
    #    f"{np.max(np.abs(differences_large)):.6e}"
    #)

def test_aircraft_control_jacobian():

    aircraft = AircraftParameters()

    Va = 25.0
    altitude = 500.0

    # Solve for full 6-DOF trim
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

    # calculate control jacobian
    B = aircraft_control_jacobian(
        state = trim_state,
        delta_e = delta_e,
        delta_a = delta_a,
        delta_r = delta_r,
        delta_t = delta_t,
        aircraft = aircraft
    )

    # check dimensions
    assert B.shape == (12, 4)

    # check that all entries are finite
    assert np.all(np.isfinite(B))

    # controls do not directly change position
    # or Euler-angle kinematics at a fixed state
    np.testing.assert_allclose(
        B[0:3, :],
        0.0,
        atol = 1e-10
    )

    np.testing.assert_allclose(
        B[6:9, :],
        0.0,
        atol = 1e-10
    )

    # positive elevator deflection produces negative pitch acceleration
    assert B[10, 0] < 0.0

    # aileron deflection produces a roll-acceleration response
    assert B[9, 1] > 0.0

def test_control_jacobian_step_size_sensitivity():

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

    base_steps = np.array([
        1e-5,
        1e-5,
        1e-5,
        1e-5
    ])

    def calculate_B(steps):
        return aircraft_control_jacobian(
            state = trim_state,
            delta_e = delta_e,
            delta_a = delta_a,
            delta_r = delta_r,
            delta_t = delta_t,
            aircraft = aircraft,
            step_sizes = steps
        )
    
    B_small = calculate_B(0.5 * base_steps)
    B_base = calculate_B(base_steps)
    B_large = calculate_B(2.0 * base_steps)

    np.testing.assert_allclose(
        B_small,
        B_base,
        rtol = 1e-4,
        atol = 1e-6
    )

    np.testing.assert_allclose(
        B_large,
        B_base,
        rtol = 1e-4,
        atol = 1e-6
    )

# Verify the analytical partial derivatives against independently calculated numerical derivatives.
def test_roll_kinematic_compensation_jacobian():

    x = np.zeros(12)

    x[6] = np.deg2rad(10.0)
    x[7] = np.deg2rad(5.0)

    x[10] = 0.2
    x[11] = 0.3

    state = AircraftState.from_array(x)

    analytical_jacobian = (
        roll_kinematic_compensation_jacobian(
            state
        )
    )

    def compensation(x_array):

        phi = x_array[6]
        theta = x_array[7]

        q = x_array[10]
        r = x_array[11]

        return np.tan(theta) * (
            q * np.sin(phi)
            + r * np.cos(phi)
        )

    numerical_jacobian = np.zeros((1, 12))

    epsilon = 1e-6

    for i in range(12):

        x_plus = x.copy()
        x_minus = x.copy()

        x_plus[i] += epsilon
        x_minus[i] -= epsilon

        numerical_jacobian[0, i] = (
            compensation(x_plus)
            - compensation(x_minus)
        ) / (2.0 * epsilon)

    np.testing.assert_allclose(
        analytical_jacobian,
        numerical_jacobian,
        rtol=1e-6,
        atol=1e-9
    )

def test_roll_attitude_pi_matrix_shape():

    A = np.zeros((12, 12))
    B = np.zeros((12, 4))

    trim_state = AircraftState.from_array(
        np.zeros(12)
    )

    A_aug = roll_attitude_pi_closed_loop_matrix(
        A=A,
        B=B,
        trim_state=trim_state,
        Kp=0.03,
        K_phi=1.0,
        Ki=0.1,
        Kff=0.17
    )

    assert A_aug.shape == (13, 13)


def test_roll_attitude_pi_integral_dynamics():

    A = np.zeros((12, 12))
    B = np.zeros((12, 4))

    trim_state = AircraftState.from_array(
        np.zeros(12)
    )

    A_aug = roll_attitude_pi_closed_loop_matrix(
        A=A,
        B=B,
        trim_state=trim_state,
        Kp=0.03,
        K_phi=1.0,
        Ki=0.1,
        Kff=0.17
    )

    expected_row = np.zeros(13)

    expected_row[6] = -1.0

    np.testing.assert_allclose(
        A_aug[12, :],
        expected_row
    )

def test_roll_attitude_pi_integral_feedback():

    A = np.zeros((12, 12))
    B = np.zeros((12, 4))

    # Aileron-to-roll-rate effectiveness
    B[9, 1] = 120.0

    trim_state = AircraftState.from_array(
        np.zeros(12)
    )

    Kp = 0.03
    Kff = 0.17
    K_phi = 1.0
    Ki = 0.1

    A_aug = roll_attitude_pi_closed_loop_matrix(
        A=A,
        B=B,
        trim_state=trim_state,
        Kp=Kp,
        K_phi=K_phi,
        Ki=Ki,
        Kff=Kff
    )

    expected_column = np.zeros(12)

    expected_column[9] = (
        120.0 * (Kp + Kff) * Ki
    )

    np.testing.assert_allclose(
        A_aug[:12, 12],
        expected_column
    )

def test_roll_attitude_pi_recovers_p_controller():

    rng = np.random.default_rng(42)

    A = rng.normal(size=(12, 12))
    B = rng.normal(size=(12, 4))

    trim_state = AircraftState.from_array(
        np.zeros(12)
    )

    Kp = 0.03
    Kff = 0.17
    K_phi = 1.0

    A_cl = roll_attitude_closed_loop_matrix(
        A=A,
        B=B,
        Kp=Kp,
        K_phi=K_phi,
        Kff=Kff
    )

    A_aug = roll_attitude_pi_closed_loop_matrix(
        A=A,
        B=B,
        trim_state=trim_state,
        Kp=Kp,
        K_phi=K_phi,
        Ki=0.0,
        Kff=Kff,
        kinematic_compensation=False
    )

    np.testing.assert_allclose(
        A_aug[:12, :12],
        A_cl
    )

    np.testing.assert_allclose(
        A_aug[:12, 12],
        np.zeros(12)
    )
















