import numpy as np
import matplotlib.pyplot as plt

from src.aircraft import AircraftParameters
from src.trim import solve_full_trim, full_trim_state
from src.linearization import (
    aircraft_state_jacobian,
    aircraft_control_jacobian
)
from src.integrator import integrate_aircraft_closed_loop
from src.controllers import (
    roll_rate_controller,
    roll_attitude_controller
)
from src.air_data import air_data
from src.state import AircraftState

def main():

    aircraft = AircraftParameters()

    Va = 25.0
    altitude = 500.0

    trim_result = solve_full_trim(
        Va=Va,
        altitude=altitude,
        aircraft=aircraft
    )

    if not trim_result.success:
        raise RuntimeError("Trim solver failed.")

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
    Kff = -A[9, 9] / B[9, 1]
    K_phi = 1.0

    print("\nExtended Roll-Attitude Validation")
    print("---------------------------------")
    print(f"Kp: {Kp:.6f} s")
    print(f"Kff: {Kff:.6f} s")
    print(f"K_phi: {K_phi:.3f} 1/s")

    def phi_command(t):

        if t < 1.0:
            return trim_state.phi

        return np.deg2rad(10.0)
    
    def control_law(t, state):

        p_cmd = roll_attitude_controller(
            phi_command=phi_command(t),
            phi_measured=state.phi,
            K_phi=K_phi
        )

        delta_a_cmd = roll_rate_controller(
            p_command=p_cmd,
            p_measured=state.p,
            delta_a_trim=delta_a,
            Kp=Kp,
            Kff=Kff
        )

        return (
            delta_e,
            delta_a_cmd,
            delta_r,
            delta_t
        )
    
    t_before = np.linspace(0.0, 1.0, 101)

    solution_before = integrate_aircraft_closed_loop(
        initial_state=trim_state,
        control_law=control_law,
        aircraft=aircraft,
        t_span=(0.0, 1.0),
        t_eval=t_before
    )

    if not solution_before.success:
        raise RuntimeError(
            solution_before.message
        )
    
    state_at_step = AircraftState.from_array(
        solution_before.y[:, -1]
    )

    t_after = np.linspace(1.0, 40.0, 3901)

    solution_after = integrate_aircraft_closed_loop(
        initial_state=state_at_step,
        control_law=control_law,
        aircraft=aircraft,
        t_span=(1.0, 40.0),
        t_eval=t_after
    )

    if not solution_after.success:
        raise RuntimeError(
            solution_after.message
        )
    
    t = np.concatenate([
        solution_before.t,
        solution_after.t[1:]
    ])

    y = np.concatenate([
        solution_before.y,
        solution_after.y[:, 1:]
    ], axis=1)

    phi_history = y[6, :]
    psi_history = y[8, :]

    p_history = y[9, :]
    r_history = y[11, :]

    altitude_history = -y[2, :]

    # Body-axis velocities
    u = y[3, :]
    v = y[4, :]
    w = y[5, :]

    # Still-air airspeed
    Va_history = np.sqrt(
        u**2 + v**2 + w**2
    )

    # Sideslip angle
    beta_history = np.arcsin(
        np.clip(
            v / np.maximum(Va_history, 1e-9),
            -1.0,
            1.0
        )
    )

    phi_commands = np.array([
        phi_command(time)
        for time in t
    ])

    fig, axes = plt.subplots(
        3, 2,
        figsize=(14, 11),
        sharex=True
    )

    # Bank angle
    axes[0, 0].plot(
        t,
        np.rad2deg(phi_history),
        label="Actual bank angle"
    )

    axes[0, 0].plot(
        t,
        np.rad2deg(phi_commands),
        "--",
        label="Commanded bank angle"
    )

    axes[0, 0].set_ylabel("Bank angle [deg]")
    axes[0, 0].set_title("Bank-Angle Tracking")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Roll rate
    axes[0, 1].plot(
        t,
        np.rad2deg(p_history)
    )

    axes[0, 1].set_ylabel("Roll rate [deg/s]")
    axes[0, 1].set_title("Roll Rate")
    axes[0, 1].grid(True)

    # Sideslip
    axes[1, 0].plot(
        t,
        np.rad2deg(beta_history)
    )

    axes[1, 0].set_ylabel("Sideslip [deg]")
    axes[1, 0].set_title("Sideslip Response")
    axes[1, 0].grid(True)

    # Yaw rate
    axes[1, 1].plot(
        t,
        np.rad2deg(r_history)
    )

    axes[1, 1].set_ylabel("Yaw rate [deg/s]")
    axes[1, 1].set_title("Yaw-Rate Response")
    axes[1, 1].grid(True)

    # Heading
    axes[2, 0].plot(
        t,
        np.rad2deg(
            np.unwrap(psi_history)
        )
    )

    axes[2, 0].set_ylabel("Heading [deg]")
    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 0].set_title("Heading Change")
    axes[2, 0].grid(True)

    # Altitude
    axes[2, 1].plot(
        t,
        altitude_history
    )

    axes[2, 1].axhline(
        altitude,
        color="gray",
        linestyle="--",
        label="Initial altitude"
    )

    axes[2, 1].set_ylabel("Altitude [m]")
    axes[2, 1].set_xlabel("Time [s]")
    axes[2, 1].set_title("Altitude Response")
    axes[2, 1].legend()
    axes[2, 1].grid(True)

    final_phi = np.rad2deg(phi_history[-1])
    final_phi_command = np.rad2deg(phi_commands[-1])

    final_phi_error = (
        final_phi_command - final_phi
    )

    final_beta = np.rad2deg(beta_history[-1])
    final_p = np.rad2deg(p_history[-1])
    final_r = np.rad2deg(r_history[-1])

    final_heading_change = np.rad2deg(
        np.unwrap(psi_history)[-1]
        - np.unwrap(psi_history)[0]
    )

    final_altitude_change = (
        altitude_history[-1] - altitude
    )

    print("\nFinal State at 40 Seconds")
    print("-------------------------")
    print(f"Bank angle: {final_phi:.4f} deg")
    print(f"Bank-angle command: {final_phi_command:.4f} deg")
    print(f"Bank-angle error: {final_phi_error:.4f} deg")
    print(f"Roll rate: {final_p:.4f} deg/s")
    print(f"Yaw rate: {final_r:.4f} deg/s")
    print(f"Sideslip: {final_beta:.4f} deg")
    print(f"Heading change: {final_heading_change:.4f} deg")
    print(f"Altitude change: {final_altitude_change:.4f} m")

    final_window = t >= 30.0

    phi_last_10 = np.rad2deg(
        phi_history[final_window]
    )

    phi_variation = (
        np.max(phi_last_10)
        - np.min(phi_last_10)
    )

    print(
        f"Bank-angle variation (30–40 s): "
        f"{phi_variation:.4f} deg"
    )

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()

    






    






