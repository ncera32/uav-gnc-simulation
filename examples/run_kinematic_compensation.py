import numpy as np
import matplotlib.pyplot as plt

from src.aircraft import AircraftParameters
from src.state import AircraftState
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

    print("\nKinematic Compensation Comparison")
    print("---------------------------------")
    print(f"Kp: {Kp:.6f} s")
    print(f"Kff: {Kff:.6f} s")
    print(f"K_phi: {K_phi:.3f} 1/s")

    phi_target = np.deg2rad(10.0)

    def phi_command(t):

        if t < 1.0:
            return trim_state.phi

        return phi_target

    def make_control_law(use_compensation):

        def control_law(t, state):

            p_cmd = roll_attitude_controller(
                phi_command=phi_command(t),
                phi_measured=state.phi,
                K_phi=K_phi,
                theta=state.theta,
                q=state.q,
                r=state.r,
                kinematic_compensation=use_compensation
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

        return control_law

    control_law_baseline = make_control_law(
        use_compensation=False
    )

    control_law_compensated = make_control_law(
        use_compensation=True
    )

    def run_simulation(control_law):

        # Before bank-angle step
        t_before = np.linspace(
            0.0, 1.0, 101
        )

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

        # After bank-angle step
        t_after = np.linspace(
            1.0, 40.0, 3901
        )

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

        return t, y
    
    t_baseline, y_baseline = run_simulation(
        control_law_baseline
    )

    t_compensated, y_compensated = run_simulation(
        control_law_compensated
    )

    fig, axes = plt.subplots(
        3, 1,
        figsize=(11, 10),
        sharex=True
    )

    phi_commands = np.array([
        phi_command(t)
        for t in t_baseline
    ])

    axes[0].plot(
        t_baseline,
        np.rad2deg(y_baseline[6, :]),
        label="Baseline"
    )

    axes[0].plot(
        t_compensated,
        np.rad2deg(y_compensated[6, :]),
        label="Kinematic compensation"
    )

    axes[0].plot(
        t_baseline,
        np.rad2deg(phi_commands),
        "--",
        label="Command",
        color="gray"
    )

    axes[0].set_ylabel("Bank angle [deg]")
    axes[0].set_title(
        "Roll-Attitude Kinematic Compensation"
    )
    axes[0].grid(True)
    axes[0].legend()

    def calculate_p_commands(t, y, use_compensation):

        commands = []

        for time, state_array in zip(t, y.T):

            state = AircraftState.from_array(
                state_array
            )

            p_cmd = roll_attitude_controller(
                phi_command=phi_command(time),
                phi_measured=state.phi,
                K_phi=K_phi,
                theta=state.theta,
                q=state.q,
                r=state.r,
                kinematic_compensation=use_compensation
            )

            commands.append(p_cmd)

        return np.asarray(commands)

    p_commands_baseline = calculate_p_commands(
        t_baseline,
        y_baseline,
        False
    )

    p_commands_compensated = calculate_p_commands(
        t_compensated,
        y_compensated,
        True
    )

    axes[1].plot(
        t_baseline,
        np.rad2deg(y_baseline[9, :]),
        label="Actual p: baseline"
    )

    axes[1].plot(
        t_compensated,
        np.rad2deg(y_compensated[9, :]),
        label="Actual p: compensated"
    )

    axes[1].plot(
        t_compensated,
        np.rad2deg(p_commands_compensated),
        "--",
        label="Commanded p: compensated"
    )

    axes[1].set_ylabel("Roll rate [deg/s]")
    axes[1].grid(True)
    axes[1].legend()

    phi_error_baseline = (
        phi_commands - y_baseline[6, :]
    )

    phi_error_compensated = (
        phi_commands - y_compensated[6, :]
    )

    axes[2].plot(
        t_baseline,
        np.rad2deg(phi_error_baseline),
        label="Baseline error"
    )

    axes[2].plot(
        t_compensated,
        np.rad2deg(phi_error_compensated),
        label="Compensated error"
    )

    axes[2].axhline(
        0.0,
        color="gray",
        linestyle="--"
    )

    axes[2].set_ylabel("Bank-angle error [deg]")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid(True)
    axes[2].legend()

    plt.tight_layout()

    final_error_baseline = np.rad2deg(
        phi_error_baseline[-1]
    )

    final_error_compensated = np.rad2deg(
        phi_error_compensated[-1]
    )

    mask = t_baseline >= 1.0

    if hasattr(np, "trapezoid"):
        integrate = np.trapezoid
    else:
        integrate = np.trapz

    iae_baseline = integrate(
        np.abs(phi_error_baseline[mask]),
        t_baseline[mask]
    )

    iae_compensated = integrate(
        np.abs(phi_error_compensated[mask]),
        t_compensated[mask]
    )

    improvement = (
        (iae_baseline - iae_compensated)
        / iae_baseline
    ) * 100.0

    print("\nKinematic Compensation Results")
    print("------------------------------")

    print(
        f"Baseline final error: "
        f"{final_error_baseline:.4f} deg"
    )

    print(
        f"Compensated final error: "
        f"{final_error_compensated:.4f} deg"
    )

    print(
        f"Baseline IAE: "
        f"{np.rad2deg(iae_baseline):.4f} deg*s"
    )

    print(
        f"Compensated IAE: "
        f"{np.rad2deg(iae_compensated):.4f} deg*s"
    )

    print(
        f"IAE improvement: "
        f"{improvement:.2f}%"
    )

    plt.show()

if __name__ == "__main__":
    main()









