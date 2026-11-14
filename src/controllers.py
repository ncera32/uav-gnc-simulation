import numpy as np

# Proportional roll-rate controller
def roll_rate_controller(
        p_command,
        p_measured,
        delta_a_trim,
        Kp,
        delta_a_limit=np.deg2rad(25.0)
):
    
    roll_rate_error = p_command - p_measured

    delta_a = (
        delta_a_trim + Kp * roll_rate_error
    )

    delta_a = np.clip(
        delta_a,
        -delta_a_limit,
        delta_a_limit
    )

    return float(delta_a)