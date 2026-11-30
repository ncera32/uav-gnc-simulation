import numpy as np

from src.state import AircraftState
from src.dynamics import aircraft_state_derivative

# Compute a numerical Jacobian using central differences

def numerical_jacobian(function, x, step_sizes):

    x = np.asarray(x, dtype=float)
    step_sizes = np.asarray(step_sizes, dtype=float)

    if x.ndim != 1:
        raise ValueError("Input x must be one-dimensional.")
    
    if step_sizes.shape != x.shape:
        raise ValueError(
            "Step sizes must match the shape of x."
        )
    
    if not np.all(np.isfinite(step_sizes)) or np.any(step_sizes <= 0):
        raise ValueError(
            "All step sizes must be finite and positive."
        )
    
    f0 = np.asarray(function(x), dtype=float)

    if f0.ndim != 1:
        raise ValueError(
            "Function output must be one-dimensional."
        )
    
    jacobian = np.zeros((f0.size, x.size))

    for j in range(x.size):

        h = step_sizes[j] 

        x_plus = x.copy()
        x_minus = x.copy()

        x_plus[j] += h
        x_minus[j] -= h

        f_plus = np.asarray(
            function(x_plus),
            dtype=float
        )

        f_minus = np.asarray(
            function(x_minus),
            dtype=float
        )

        jacobian[:, j] = (
            f_plus - f_minus
        ) / (2.0 * h)

    return jacobian


# Calculate the state Jacobian A for the nonlinear aircraft model

def aircraft_state_jacobian(
        state,
        delta_e,
        delta_a,
        delta_r,
        delta_t,
        aircraft,
        step_sizes=None
):
    
    x0 = state.to_array()

    def dynamics_from_array(x):

        current_state = AircraftState.from_array(x)

        return aircraft_state_derivative(
            state = current_state,
            delta_e = delta_e,
            delta_a = delta_a,
            delta_r = delta_r,
            delta_t = delta_t,
            aircraft = aircraft
        )
    
    # perturbation sizes follow the established state order:
    # [pn, pe, pd, u, v, w, phi, theta, psi, p, q, r]

    if step_sizes is None:
        step_sizes = np.array([
        1e-3, # pn [m]
        1e-3, # pe [m]
        1e-3, # pd [m]

        1e-4, # u [m/s]
        1e-4, # v [m/s]
        1e-4, # w [m/s]

        1e-5, # phi [rad]
        1e-5, # theta [rad]
        1e-5, # psi [rad]

        1e-5, # p [rad/s]
        1e-5, # q [rad/s]
        1e-5  # r [rad/s]
    ])


    #step_sizes = np.array([
    #    1e-3, # pn [m]
    #    1e-3, # pe [m]
    #    1e-3, # pd [m]

    #    1e-4, # u [m/s]
    #    1e-4, # v [m/s]
    #    1e-4, # w [m/s]

    #    1e-5, # phi [rad]
    #    1e-5, # theta [rad]
    #    1e-5, # psi [rad]

    #    1e-5, # p [rad/s]
    #    1e-5, # q [rad/s]
    #    1e-5  # r [rad/s]
    #])

    return numerical_jacobian(
        function = dynamics_from_array,
        x = x0,
        step_sizes = step_sizes
    )


# Calculate the control Jacobian B for the nonlinear aircraft model.

# Control order: [delta_e, delta_a, delta_r, delta_t]

def aircraft_control_jacobian(
        state,
        delta_e,
        delta_a,
        delta_r,
        delta_t,
        aircraft,
        step_sizes=None
):
    # Trimmed control vector
    u0 = np.array([
        delta_e,
        delta_a,
        delta_r,
        delta_t
    ], dtype=float)

    # default control perturbations
    if step_sizes is None:
        step_sizes = np.array([
            1e-5, # elevator [rad]
            1e-5, # aileron [rad]
            1e-5, # rudder [rad]
            1e-5 # throttle [dimensionless]
        ])

    def dynamics_from_controls(controls):

        delta_e_current = controls[0]
        delta_a_current = controls[1]
        delta_r_current = controls[2]
        delta_t_current = controls[3]

        return aircraft_state_derivative(
            state = state,
            delta_e = delta_e_current,
            delta_a = delta_a_current,
            delta_r = delta_r_current,
            delta_t = delta_t_current,
            aircraft = aircraft
        )
    
    B = numerical_jacobian(
        function = dynamics_from_controls,
        x = u0,
        step_sizes = step_sizes
    )

    return B

# Construct the closed-loop state matrix for cascaded roll-attitude control.
def roll_attitude_closed_loop_matrix(
        A,
        B,
        Kp,
        K_phi,
        Kff = 0.0
):
    
    K = np.zeros((4, 12))

    # Aileron feedback from bank-angle error
    K[1, 6] = (Kp + Kff) * K_phi

    # Aileron feedback from roll-rate error
    K[1, 9] = Kp

    A_cl = A - B @ K

    return A_cl

# Calculate the Jacobian of the roll-attitude
# kinematic compensation term with respect
# to the 12 aircraft states.
def roll_kinematic_compensation_jacobian(state):

    phi = state.phi
    theta = state.theta

    q = state.q
    r = state.r

    C_kin_x = np.zeros((1, 12))

    # Partial derivative with respect to phi
    C_kin_x[0, 6] = np.tan(theta) * (
        q * np.cos(phi)
        - r * np.sin(phi)
    )

    # Partial derivative with respect to theta
    C_kin_x[0, 7] = (
        1.0 / np.cos(theta)**2
    ) * (
        q * np.sin(phi)
        + r * np.cos(phi)
    )

    # Partial derivative with respect to q
    C_kin_x[0, 10] = (
        np.tan(theta) * np.sin(phi)
    )

    # Partial derivative with respect to r
    C_kin_x[0, 11] = (
        np.tan(theta) * np.cos(phi)
    )

    return C_kin_x

"""
Construct the augmented closed-loop state matrix for cascaded roll-attitude PI control.

Augmented state vector:
[12 aircraft states, integral_error]

Assumes constant bank-angle reference and unsaturated controller operation.
"""

def roll_attitude_pi_closed_loop_matrix(
        A,
        B,
        trim_state,
        Kp,
        K_phi,
        Ki,
        Kff = 0.0,
        kinematic_compensation = True
):
    
    A = np.asarray(A)
    B = np.asarray(B)

    if A.shape != (12, 12):
        raise ValueError(
            "A must have shape (12, 12)."
        )

    if B.shape != (12, 4):
        raise ValueError(
            "B must have shape (12, 4)."
        )

    # Combined roll-rate command gain
    K_command = Kp + Kff

    # Aircraft-state feedback matrix
    K_x = np.zeros((4, 12))

    # Bank-angle feedback
    K_x[1, 6] = K_command * K_phi

    # Body-axis roll-rate feedback
    K_x[1, 9] = Kp

    # Kinematic compensation feedback
    if kinematic_compensation:

        C_kin_x = (
            roll_kinematic_compensation_jacobian(
                trim_state
            )
        )

        K_x[1, :] += (
            K_command * C_kin_x[0, :]
        )

    # Integral-state feedback matrix
    K_eta = np.zeros((4, 1))

    K_eta[1, 0] = K_command * Ki

    # Bank-angle state selection
    C_phi = np.zeros((1, 12))

    C_phi[0, 6] = 1.0

    # Construct augmented closed-loop matrix
    A_aug = np.block([
        [A - B @ K_x, B @ K_eta],
        [-C_phi, np.zeros((1, 1))]
    ])

    return A_aug


    


    













    
    

