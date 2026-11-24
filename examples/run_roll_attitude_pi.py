import numpy as np
import matplotlib.pyplot as plt

from src.aircraft import AircraftParameters
from src.state import AircraftState
from src.trim import solve_full_trim, full_trim_state
from src.linearization import (
    aircraft_state_jacobian,
    aircraft_control_jacobian
)
from src.controllers import (
    roll_rate_controller,
    roll_attitude_controller,
    roll_attitude_integral_derivative
)
from src.integrator import (
    integrate_aircraft_with_controller_state
)


def main():

    # --------------------------------------------------
    # 1. Aircraft and trim condition
    # --------------------------------------------------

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

    # --------------------------------------------------
    # 2. Linearized model and controller gains
    # --------------------------------------------------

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

    desired_roll_pole = -25.0

    Kp = (
        A[9, 9] - desired_roll_pole
    ) / B[9, 1]

    Kff = -A[9, 9] / B[9, 1]

    K_phi = 1.0
    Ki = 0.1

    p_limit = np.deg2rad(20.0)

    print("\nRoll-Attitude PI Controller")
    print("---------------------------")
    print(f"Kp: {Kp:.6f} s")
    print(f"Kff: {Kff:.6f} s")
    print(f"K_phi: {K_phi:.6f} 1/s")
    print(f"Ki: {Ki:.6f} 1/s^2")

    # --------------------------------------------------
    # 3. Bank-angle command
    # --------------------------------------------------

    phi_target = np.deg2rad(10.0)

    step_time = 1.0
    #simulation_time = 40.0
    simulation_time = 100.0

    def phi_command(t):

        if t < step_time:
            return trim_state.phi

        return phi_target

    # --------------------------------------------------
    # 4. Controller factory
    # --------------------------------------------------

    def make_control_law(integral_gain, phi_cmd):

        def control_law(t, state, integral_error):

            # Outer roll-attitude controller
            p_cmd = roll_attitude_controller(
                phi_command=phi_cmd,
                phi_measured=state.phi,
                K_phi=K_phi,
                Ki=integral_gain,
                integral_error=integral_error,
                theta=state.theta,
                q=state.q,
                r=state.r,
                kinematic_compensation=True,
                p_limit=p_limit
            )

            # Inner roll-rate controller
            delta_a_cmd = roll_rate_controller(
                p_command=p_cmd,
                p_measured=state.p,
                delta_a_trim=delta_a,
                Kp=Kp,
                Kff=Kff
            )

            # Integral-error derivative with anti-windup
            if integral_gain > 0.0:

                eta_dot = roll_attitude_integral_derivative(
                    phi_command=phi_cmd,
                    phi_measured=state.phi,
                    integral_error=integral_error,
                    K_phi=K_phi,
                    Ki=integral_gain,
                    p_limit=p_limit,
                    theta=state.theta,
                    q=state.q,
                    r=state.r,
                    kinematic_compensation=True
                )

            else:
                eta_dot = 0.0

            return (
                delta_e,
                delta_a_cmd,
                delta_r,
                delta_t,
                eta_dot
            )

        return control_law

    # --------------------------------------------------
    # 5. Two-segment nonlinear simulation
    # --------------------------------------------------

    def run_simulation(integral_gain):

        # Segment 1: before the bank-angle step
        #t_before = np.linspace(
        #    0.0,
        #    step_time,
        #    101
        #)

        dt = 0.01

        t_before = np.linspace(
            0.0,
            step_time,
            int(round(step_time / dt)) + 1
        )

        control_before = make_control_law(
            integral_gain=integral_gain,
            phi_cmd=trim_state.phi
        )

        solution_before = (
            integrate_aircraft_with_controller_state(
                initial_state=trim_state,
                initial_integral_error=0.0,
                control_law=control_before,
                aircraft=aircraft,
                t_span=(0.0, step_time),
                t_eval=t_before
            )
        )

        if not solution_before.success:
            raise RuntimeError(
                solution_before.message
            )

        # Carry all 13 states into segment 2
        state_at_step = AircraftState.from_array(
            solution_before.y[:12, -1]
        )

        integral_at_step = (
            solution_before.y[12, -1]
        )

        # Segment 2: after the bank-angle step
        #t_after = np.linspace(
        #   step_time,
        #    simulation_time,
        #    3901
        #)

        t_after = np.linspace(
            step_time,
            simulation_time,
            int(round((simulation_time - step_time) / dt)) + 1
        )

        control_after = make_control_law(
            integral_gain=integral_gain,
            phi_cmd=phi_target
        )

        solution_after = (
            integrate_aircraft_with_controller_state(
                initial_state=state_at_step,
                initial_integral_error=integral_at_step,
                control_law=control_after,
                aircraft=aircraft,
                t_span=(step_time, simulation_time),
                t_eval=t_after
            )
        )

        if not solution_after.success:
            raise RuntimeError(
                solution_after.message
            )

        # Combine trajectories, removing duplicate t=1
        t = np.concatenate([
            solution_before.t,
            solution_after.t[1:]
        ])

        y = np.concatenate([
            solution_before.y,
            solution_after.y[:, 1:]
        ], axis=1)

        return t, y

    # --------------------------------------------------
    # 6. Run baseline and PI simulations
    # --------------------------------------------------

    t_p, y_p = run_simulation(
        integral_gain=0.0
    )

    t_pi, y_pi = run_simulation(
        integral_gain=Ki
    )

    # --------------------------------------------------
    # 7. Extract state histories
    # --------------------------------------------------

    phi_p = y_p[6, :]
    phi_pi = y_pi[6, :]

    p_p = y_p[9, :]
    p_pi = y_pi[9, :]

    eta_p = y_p[12, :]
    eta_pi = y_pi[12, :]

    phi_commands = np.array([
        phi_command(time)
        for time in t_p
    ])

    error_p = phi_commands - phi_p
    error_pi = phi_commands - phi_pi

    # --------------------------------------------------
    # 8. Reconstruct commanded roll-rate histories
    # --------------------------------------------------

    def calculate_p_commands(t, y, integral_gain):

        p_commands = []

        for time, state_array in zip(t, y.T):

            state = AircraftState.from_array(
                state_array[:12]
            )

            integral_error = state_array[12]

            p_cmd = roll_attitude_controller(
                phi_command=phi_command(time),
                phi_measured=state.phi,
                K_phi=K_phi,
                Ki=integral_gain,
                integral_error=integral_error,
                theta=state.theta,
                q=state.q,
                r=state.r,
                kinematic_compensation=True,
                p_limit=p_limit
            )

            p_commands.append(p_cmd)

        return np.asarray(p_commands)

    p_cmd_p = calculate_p_commands(
        t_p,
        y_p,
        integral_gain=0.0
    )

    p_cmd_pi = calculate_p_commands(
        t_pi,
        y_pi,
        integral_gain=Ki
    )

    # --------------------------------------------------
    # 9. Performance metrics
    # --------------------------------------------------

    mask = t_p >= step_time

    final_error_p = np.rad2deg(
        error_p[-1]
    )

    final_error_pi = np.rad2deg(
        error_pi[-1]
    )

    # Integrated absolute error (IAE)
    iae_p = np.rad2deg(
        np.trapezoid(
            np.abs(error_p[mask]),
            t_p[mask]
        )
    )

    iae_pi = np.rad2deg(
        np.trapezoid(
            np.abs(error_pi[mask]),
            t_pi[mask]
        )
    )

    iae_improvement = (
        (iae_p - iae_pi) / iae_p
    ) * 100.0

    # Maximum overshoot above target
    overshoot_p = max(
        0.0,
        np.rad2deg(
            np.max(phi_p[mask]) - phi_target
        )
    )

    overshoot_pi = max(
        0.0,
        np.rad2deg(
            np.max(phi_pi[mask]) - phi_target
        )
    )

    # Final integral state
    final_eta = eta_pi[-1]

    # Variation over the final 10 seconds
    #final_mask = t_pi >= 30.0

    final_window = 10.0

    final_mask = (
        t_pi >= simulation_time - final_window
    )

    phi_variation_pi = np.rad2deg(
        np.ptp(phi_pi[final_mask])
    )

    eta_variation_pi = np.ptp(
    eta_pi[final_mask]
)

    print(
        f"PI integral-state variation "
        f"(final 10 s): "
        f"{eta_variation_pi:.8f} rad*s"
    )

    print("\nBank-Angle Tracking Performance")
    print("--------------------------------")

    print(f"P final error: {final_error_p:.4f} deg")
    print(f"PI final error: {final_error_pi:.4f} deg")

    print(f"P IAE: {iae_p:.4f} deg*s")
    print(f"PI IAE: {iae_pi:.4f} deg*s")
    print(f"IAE improvement: {iae_improvement:.2f}%")

    print(f"P overshoot: {overshoot_p:.4f} deg")
    print(f"PI overshoot: {overshoot_pi:.4f} deg")

    print(
        f"PI final integral state: "
        f"{final_eta:.6f} rad*s"
    )

    print(
        f"PI bank-angle variation: "
        f"{phi_variation_pi:.6f} deg"
    )

    # --------------------------------------------------
    # 10. Plot results
    # --------------------------------------------------

    fig, axes = plt.subplots(
        4, 1,
        figsize=(12, 13),
        sharex=True
    )

    # Bank-angle tracking
    axes[0].plot(
        t_p,
        np.rad2deg(phi_p),
        label="P + compensation"
    )

    axes[0].plot(
        t_pi,
        np.rad2deg(phi_pi),
        label="PI + compensation"
    )

    axes[0].plot(
        t_p,
        np.rad2deg(phi_commands),
        "--",
        color="gray",
        label="Bank-angle command"
    )

    axes[0].set_ylabel("Bank angle [deg]")
    axes[0].set_title("Roll-Attitude PI Control")
    axes[0].legend()
    axes[0].grid(True)

    # Bank-angle tracking error
    axes[1].plot(
        t_p,
        np.rad2deg(error_p),
        label="P error"
    )

    axes[1].plot(
        t_pi,
        np.rad2deg(error_pi),
        label="PI error"
    )

    axes[1].axhline(
        0.0,
        color="gray",
        linestyle="--"
    )

    axes[1].set_ylabel("Bank-angle error [deg]")
    axes[1].legend()
    axes[1].grid(True)

    # Actual and commanded roll rates
    axes[2].plot(
        t_p,
        np.rad2deg(p_p),
        label="Actual p: P"
    )

    axes[2].plot(
        t_pi,
        np.rad2deg(p_pi),
        label="Actual p: PI"
    )

    axes[2].plot(
        t_pi,
        np.rad2deg(p_cmd_pi),
        "--",
        label="Commanded p: PI"
    )

    axes[2].set_ylabel("Roll rate [deg/s]")
    axes[2].legend()
    axes[2].grid(True)

    # Integral-error state
    axes[3].plot(
        t_pi,
        eta_pi,
        label="PI integral state"
    )

    axes[3].axhline(
        0.0,
        color="gray",
        linestyle="--"
    )

    axes[3].set_ylabel("Integral error [rad*s]")
    axes[3].set_xlabel("Time [s]")
    axes[3].legend()
    axes[3].grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
