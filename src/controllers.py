import numpy as np

# Proportional roll-rate controller with optional feedforward
def roll_rate_controller(
        p_command,
        p_measured,
        delta_a_trim,
        Kp,
        delta_a_limit=np.deg2rad(25.0),
        Kff = 0.0
):
    
    roll_rate_error = p_command - p_measured

    feedback = Kp * roll_rate_error

    feedforward = Kff * p_command

    delta_a = (
        delta_a_trim + feedback + feedforward
    )

    delta_a = np.clip(
        delta_a,
        -delta_a_limit,
        delta_a_limit
    )

    return float(delta_a)

# Proportional roll-attitude controller. Converts bank-angle error into a commanded roll rate.
# NEW --> Proportional roll-attitude controller with optional Euler-angle kinematic compensation.
# NEW --> Cascaded roll-attitude outer-loop controller. Supports proportional control, optional integral action, and Euler-angle kinematic compensation. All angles and rates use radians
def roll_attitude_controller(
        phi_command,
        phi_measured,
        K_phi,
        p_limit = np.deg2rad(20.0),
        theta = 0.0,
        q = 0.0,
        r = 0.0,
        kinematic_compensation = False,
        integral_error = 0.0,
        Ki = 0.0
):
    
    phi_error = phi_command - phi_measured

    phi_dot_command = K_phi * phi_error + Ki * integral_error

    if kinematic_compensation:

        kinematic_term = np.tan(theta) * (
            q * np.sin(phi_measured)
            + r * np.cos(phi_measured)
        )

        #p_command = (
        #   phi_dot_command - kinematic_term
        #)
    
    else:

        kinematic_term = 0.0
        
        #p_command = phi_dot_command

    p_command = (
        phi_dot_command - kinematic_term
    )

    p_command = np.clip(
        p_command,
        -p_limit,
        p_limit
    )

    return float(p_command)


def roll_attitude_integral_derivative(
    phi_command,
    phi_measured,
    integral_error,
    K_phi,
    Ki,
    p_limit,
    theta=0.0,
    q=0.0,
    r=0.0,
    kinematic_compensation=False
):
    """
    Integral-error derivative with conditional
    integration anti-windup.
    """

    phi_error = phi_command - phi_measured

    p_unsaturated = (
        K_phi * phi_error
        + Ki * integral_error
    )

    if kinematic_compensation:

        p_unsaturated -= np.tan(theta) * (
            q * np.sin(phi_measured)
            + r * np.cos(phi_measured)
        )

    # Stop integrating only when saturated and
    # the error would drive further into saturation.
    upper_windup = (
        p_unsaturated >= p_limit
        and phi_error > 0.0
    )

    lower_windup = (
        p_unsaturated <= -p_limit
        and phi_error < 0.0
    )

    if upper_windup or lower_windup:
        return 0.0

    return float(phi_error)
