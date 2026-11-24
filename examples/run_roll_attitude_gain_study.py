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
from src.performance import step_response_metrics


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
    #Ki = 0.1

    integral_gains = [
        0.0,
        0.025,
        0.05,
        0.1,
        0.2
    ]

    #simulation_time = 100.0
    #step_time = 1.0
    #dt = 0.01

    #phi_target = np.deg2rad(10.0)

    p_limit = np.deg2rad(20.0)

    print("\nRoll-Attitude PI Controller")
    print("---------------------------")
    print(f"Kp: {Kp:.6f} s")
    print(f"Kff: {Kff:.6f} s")
    print(f"K_phi: {K_phi:.6f} 1/s")
    #print(f"Ki: {Ki:.6f} 1/s^2")

    # --------------------------------------------------
    # 3. Bank-angle command
    # --------------------------------------------------

    phi_target = np.deg2rad(10.0)

    step_time = 1.0
    #simulation_time = 40.0
    simulation_time = 100.0
    dt = 0.01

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
    # Run integral-gain sensitivity study
    # --------------------------------------------------

    results = {}

    for Ki in integral_gains:

        print(f"\nSimulating Ki = {Ki:.3f} 1/s^2")

        t, y = run_simulation(
            integral_gain=Ki
        )

        phi_history = y[6, :]
        p_history = y[9, :]
        eta_history = y[12, :]

        phi_commands = np.where(
            t < step_time,
            trim_state.phi,
            phi_target
        )

        phi_error = (
            phi_commands - phi_history
        )

        # Calculate response metrics in degrees
        metrics = step_response_metrics(
            t=t,
            response=np.rad2deg(phi_history),
            initial_value=np.rad2deg(
                trim_state.phi
            ),
            target_value=np.rad2deg(
                phi_target
            ),
            step_time=step_time
        )

        # Final 10-second performance
        final_mask = (
            t >= simulation_time - 10.0
        )

        metrics["phi_variation"] = np.rad2deg(
            np.ptp(phi_history[final_mask])
        )

        metrics["eta_variation"] = np.ptp(
            eta_history[final_mask]
        )

        metrics["final_eta"] = eta_history[-1]

        metrics["max_final_window_error"] = (
            np.rad2deg(
                np.max(
                    np.abs(phi_error[final_mask])
                )
            )
        )

        # Monitor altitude and airspeed drift
        altitude_history = -y[2, :]

        airspeed_history = np.linalg.norm(
            y[3:6, :],
            axis=0
        )

        metrics["altitude_change"] = (
            altitude_history[-1]
            - altitude_history[0]
        )

        metrics["airspeed_change"] = (
            airspeed_history[-1]
            - airspeed_history[0]
        )

        # Reconstruct aileron commands
        aileron_history = []

        for time, state_array in zip(t, y.T):

            state = AircraftState.from_array(
                state_array[:12]
            )

            integral_error = state_array[12]

            phi_cmd = (
                trim_state.phi
                if time < step_time
                else phi_target
            )

            p_cmd = roll_attitude_controller(
                phi_command=phi_cmd,
                phi_measured=state.phi,
                K_phi=K_phi,
                Ki=Ki,
                integral_error=integral_error,
                theta=state.theta,
                q=state.q,
                r=state.r,
                kinematic_compensation=True,
                p_limit=p_limit
            )

            delta_a_cmd = roll_rate_controller(
                p_command=p_cmd,
                p_measured=state.p,
                delta_a_trim=delta_a,
                Kp=Kp,
                Kff=Kff
            )

            aileron_history.append(
                delta_a_cmd
            )

        aileron_history = np.asarray(
            aileron_history
        )

        metrics["max_aileron"] = np.rad2deg(
            np.max(
                np.abs(aileron_history)
            )
        )

        results[Ki] = {
            "t": t,
            "y": y,
            "phi": phi_history,
            "phi_error": phi_error,
            "p": p_history,
            "eta": eta_history,
            "aileron": aileron_history,
            "metrics": metrics
        }

    # --------------------------------------------------
    # Print performance comparison
    # --------------------------------------------------

    print("\nRoll-Attitude Gain Study")
    print("=" * 88)

    print(
        f"{'Ki':>7}"
        f"{'Error [deg]':>14}"
        f"{'IAE [deg*s]':>14}"
        f"{'OS [%]':>12}"
        f"{'Rise [s]':>12}"
        f"{'Settle [s]':>14}"
    )

    print("-" * 88)

    for Ki, result in results.items():

        m = result["metrics"]

        settling_text = (
            f"{m['settling_time']:.3f}"
            if np.isfinite(m["settling_time"])
            else "Not settled"
        )

        print(
            f"{Ki:>7.3f}"
            f"{m['final_error']:>14.5f}"
            f"{m['iae']:>14.4f}"
            f"{m['overshoot_percent']:>12.3f}"
            f"{m['rise_time']:>12.3f}"
            f"{settling_text:>14}"
        )

    # --------------------------------------------------
    # Print additional validation metrics
    # --------------------------------------------------

    print("\nAdditional Validation Metrics")
    print("=" * 60)

    for Ki, result in results.items():

        m = result["metrics"]

        print(f"\nKi = {Ki:.3f} 1/s^2")

        print(
            f"Final bank-angle variation: "
            f"{m['phi_variation']:.6f} deg"
        )

        print(
            f"Max final-window error: "
            f"{m['max_final_window_error']:.6f} deg"
        )

        print(
            f"Final integral state: "
            f"{m['final_eta']:.6f} rad*s"
        )

        print(
            f"Integral-state variation: "
            f"{m['eta_variation']:.6f} rad*s"
        )

        print(
            f"Maximum absolute aileron command: "
            f"{m['max_aileron']:.4f} deg"
        )

        print(
            f"Altitude change: "
            f"{m['altitude_change']:.4f} m"
        )

        print(
            f"Airspeed change: "
            f"{m['airspeed_change']:.4f} m/s"
        )

    # --------------------------------------------------
    # Plot gain sensitivity
    # --------------------------------------------------

    fig, axes = plt.subplots(
        4, 1,
        figsize=(12, 13),
        sharex=True
    )

    for Ki, result in results.items():

        t = result["t"]

        label = (
            "P controller"
            if Ki == 0.0
            else f"Ki = {Ki:.3f}"
        )

        axes[0].plot(
            t,
            np.rad2deg(result["phi"]),
            label=label
        )

        axes[1].plot(
            t,
            np.rad2deg(result["phi_error"]),
            label=label
        )

        axes[2].plot(
            t,
            result["eta"],
            label=label
        )

        axes[3].plot(
            t,
            np.rad2deg(result["aileron"]),
            label=label
        )

    # Bank-angle command
    t_reference = results[0.0]["t"]

    phi_reference = np.where(
        t_reference < step_time,
        trim_state.phi,
        phi_target
    )

    axes[0].plot(
        t_reference,
        np.rad2deg(phi_reference),
        "--",
        color="gray",
        label="Command"
    )

    # Settling tolerance band
    settling_tolerance = (
        0.02
        * abs(phi_target - trim_state.phi)
    )

    axes[0].axhspan(
        np.rad2deg(
            phi_target - settling_tolerance
        ),
        np.rad2deg(
            phi_target + settling_tolerance
        ),
        xmin=step_time / simulation_time,
        xmax=1.0,
        color="gray",
        alpha=0.12,
        label="2% settling band"
    )

    axes[0].set_ylabel("Bank angle [deg]")
    axes[0].set_title(
        "Roll-Attitude Integral-Gain Sensitivity"
    )

    axes[1].axhline(
        0.0,
        color="gray",
        linestyle="--"
    )

    axes[1].set_ylabel(
        "Bank-angle error [deg]"
    )

    axes[2].set_ylabel(
        "Integral error [rad*s]"
    )

    axes[3].set_ylabel(
        "Aileron command [deg]"
    )

    axes[3].set_xlabel("Time [s]")

    for ax in axes:

        ax.grid(True)
        ax.legend()

    axes[0].set_xlim(
        0.0,
        simulation_time
    )

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()