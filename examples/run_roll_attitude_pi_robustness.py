import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path
from scipy.integrate import trapezoid

from src.aircraft import AircraftParameters
from src.state import AircraftState
from src.trim import solve_full_trim, full_trim_state
from src.linearization import (
    aircraft_state_jacobian,
    aircraft_control_jacobian,
    roll_attitude_pi_closed_loop_matrix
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
from src.stability import extract_state_subsystem

def evaluate_stability(
    A,
    B,
    trim_state,
    Kp,
    Kff,
    K_phi,
    Ki,
    tolerance=1e-6
):
    """
    Evaluate local closed-loop stability for
    a candidate roll-attitude PI controller.
    """

    A_aug = roll_attitude_pi_closed_loop_matrix(
        A=A,
        B=B,
        trim_state=trim_state,
        Kp=Kp,
        K_phi=K_phi,
        Ki=Ki,
        Kff=Kff,
        kinematic_compensation=True
    )

    lateral_indices = [
        4, 9, 11, 6, 12
    ]

    A_lat = extract_state_subsystem(
        A_aug,
        lateral_indices
    )

    eigenvalues_lat = np.linalg.eigvals(
        A_lat
    )

    eigenvalues_full = np.linalg.eigvals(
        A_aug
    )

    # Dominant lateral eigenvalue
    dominant_lat = eigenvalues_lat[
        np.argmax(eigenvalues_lat.real)
    ]

    # Lateral stability
    lateral_stable = np.all(
        eigenvalues_lat.real < -tolerance
    )

    # Full-system eigenvalue classification
    unstable_full = np.sum(
        eigenvalues_full.real > tolerance
    )

    neutral_full = np.sum(
        np.abs(eigenvalues_full.real)
        <= tolerance
    )

    stable = (
        lateral_stable
        and unstable_full == 0
    )

    if lateral_stable:

        time_constant = (
            -1.0 / dominant_lat.real
        )

    else:

        time_constant = np.nan

    return {
        "stable": bool(stable),
        "lateral_stable": bool(lateral_stable),
        "unstable_full": int(unstable_full),
        "neutral_full": int(neutral_full),
        "dominant_real": float(
            dominant_lat.real
        ),
        "dominant_imag": float(
            abs(dominant_lat.imag)
        ),
        "time_constant": float(
            time_constant
        )
    }


def evaluate_requirements(metrics):
    """
    Evaluate preliminary roll-attitude
    controller performance objectives.
    """

    checks = {

        "final_error": (
            abs(metrics["final_error"])
            <= 0.05
        ),

        "final_window_error": (
            metrics["max_final_window_error"]
            <= 0.05
        ),

        "overshoot": (
            metrics["overshoot_percent"]
            <= 10.0
        ),

        "rise_time": (
            np.isfinite(metrics["rise_time"])
            and metrics["rise_time"] <= 5.0
        ),

        "settling_time": (
            np.isfinite(
                metrics["settling_time"]
            )
            and metrics["settling_time"] <= 25.0
        ),

        "bank_angle_variation": (
            metrics["phi_variation"]
            <= 0.05
        )
    }

    return {
        "checks": checks,
        "passed": bool(all(checks.values())),
        "num_passed": int(sum(checks.values())),
        "num_requirements": len(checks)
    }

def calculate_roll_rate_saturation_metrics(
    t,
    p_raw,
    p_cmd,
    p_limit,
    step_time
):
    """
    Calculate roll-rate command saturation metrics
    over the post-command simulation interval.

    Parameters
    ----------
    t : ndarray
        Simulation time [s].
    p_raw : ndarray
        Unconstrained roll-rate command [rad/s].
    p_cmd : ndarray
        Limited roll-rate command [rad/s].
    p_limit : float
        Absolute roll-rate command limit [rad/s].
    step_time : float
        Bank-angle command application time [s].

    Returns
    -------
    metrics : dict
        Roll-rate command saturation metrics.
    """

    t = np.asarray(t)
    p_raw = np.asarray(p_raw)
    p_cmd = np.asarray(p_cmd)

    # Restrict analysis to the commanded maneuver
    mask = t >= step_time

    t_post = t[mask]
    p_raw_post = p_raw[mask]
    p_cmd_post = p_cmd[mask]

    if len(t_post) < 2:
        raise ValueError(
            "Insufficient post-command samples."
        )

    maneuver_duration = t_post[-1] - t_post[0]

    if maneuver_duration <= 0.0:
        raise ValueError(
            "Maneuver duration must be positive."
        )

    # Numerical tolerance for saturation detection
    tolerance = 1e-8

    # Identify where the raw command exceeds the limit
    saturated = (
        np.abs(p_raw_post) > p_limit + tolerance
    )

    # Approximate total saturation duration
    saturation_duration = trapezoid(
        saturated.astype(float),
        t_post
    )

    saturation_percentage = (
        100.0
        * saturation_duration
        / maneuver_duration
    )

    # Amount by which the raw command exceeds the limit
    saturation_excess = np.maximum(
        np.abs(p_raw_post) - p_limit,
        0.0
    )

    metrics = {
        "max_raw_roll_rate_deg_s": float(
            np.rad2deg(
                np.max(np.abs(p_raw_post))
            )
        ),

        "max_commanded_roll_rate_deg_s": float(
            np.rad2deg(
                np.max(np.abs(p_cmd_post))
            )
        ),

        "saturation_duration_s": float(
            saturation_duration
        ),

        "saturation_percentage": float(
            saturation_percentage
        ),

        "max_saturation_excess_deg_s": float(
            np.rad2deg(
                np.max(saturation_excess)
            )
        )
    }

    return metrics

def calculate_control_effort_metrics(
    t,
    delta_a_history,
    delta_a_trim,
    step_time
):
    """
    Calculate aileron control effort relative to trim.

    Parameters
    ----------
    t : ndarray
        Simulation time [s].
    delta_a_history : ndarray
        Aileron command history [rad].
    delta_a_trim : float
        Trim aileron deflection [rad].
    step_time : float
        Bank-angle command application time [s].

    Returns
    -------
    metrics : dict
        Aileron control-effort metrics.
    """

    t = np.asarray(t)
    delta_a_history = np.asarray(delta_a_history)

    mask = t >= step_time

    t_post = t[mask]

    if len(t_post) < 2:
        raise ValueError(
            "Insufficient post-command samples."
        )

    delta_a_post = delta_a_history[mask]

    maneuver_duration = t_post[-1] - t_post[0]

    if maneuver_duration <= 0.0:
        raise ValueError(
            "Maneuver duration must be positive."
        )

    # Aileron deflection relative to trim
    delta_a_perturbation = (
        delta_a_post - delta_a_trim
    )

    delta_a_perturbation_deg = np.rad2deg(
        delta_a_perturbation
    )

    # Integrated squared control effort
    control_effort = trapezoid(
        delta_a_perturbation_deg**2,
        t_post
    )

    # Time-weighted RMS control effort
    rms_aileron = np.sqrt(
        control_effort / maneuver_duration
    )

    metrics = {
        "aileron_control_effort_deg2_s": float(
            control_effort
        ),

        "rms_aileron_perturbation_deg": float(
            rms_aileron
        )
    }

    return metrics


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
       (A[9, 9] - desired_roll_pole)
       / B [9, 1]
    )

    Kff = -A[9, 9] / B[9, 1]

    # Controller configurations
    controller_configurations = [
        {
            "name": "Provisional",
            "K_phi": 2.50,
            "Ki": 0.250
        },
        {
            "name": "Alternative",
            "K_phi": 2.50,
            "Ki": 0.300
        },
        {
            "name": "Minimum IAE",
            "K_phi": 3.00,
            "Ki": 0.300
        }
    ]

    # Bank-angle command test cases
    bank_commands_deg = [
        5.0, -5.0,
        10.0, -10.0,
        20.0, -20.0,
        30.0, -30.0
    ]

    # roll-rate command limit
    p_limit = np.deg2rad(20.0)

    print("\nRoll-Attitude PI Robustness Validation")
    print("=" * 50)

    print(f"Trim airspeed: {Va:.2f} m/s")
    print(f"Trim altitude: {altitude:.2f} m")

    print(f"Kp: {Kp:.6f} s")
    print(f"Kff: {Kff:.6f} s")

    print(
        f"Roll-rate command limit: "
        f"{np.rad2deg(p_limit):.2f} deg/s"
    )

    print("\nController configurations:")

    for controller in controller_configurations:

        print(
            f"  {controller['name']}: "
            f"K_phi = {controller['K_phi']:.3f}, "
            f"Ki = {controller['Ki']:.3f}"
        )

    print(f"\nBank-angle commands: {bank_commands_deg}")

    print(
        f"Total test cases: "
        f"{len(controller_configurations) * len(bank_commands_deg)}"
    )

    # --------------------------------------------------
    # 3. Simulation configuration
    # --------------------------------------------------

    step_time = 1.0
    simulation_time = 100.0
    dt = 0.01

    # --------------------------------------------------
    # 4. Controller factory
    # --------------------------------------------------

    def make_control_law(integral_gain, proportional_gain, phi_cmd):

        def control_law(t, state, integral_error):

            # Outer roll-attitude controller
            p_cmd = roll_attitude_controller(
                phi_command=phi_cmd,
                phi_measured=state.phi,
                K_phi=proportional_gain,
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
                    K_phi=proportional_gain,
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

    def run_simulation(proportional_gain, integral_gain, phi_target):

        # Segment 1: before the bank-angle step

        t_before = np.linspace(
            0.0,
            step_time,
            int(round(step_time / dt)) + 1
        )

        control_before = make_control_law(
            integral_gain=integral_gain,
            proportional_gain=proportional_gain,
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

        t_after = np.linspace(
            step_time,
            simulation_time,
            int(round((simulation_time - step_time) / dt)) + 1
        )

        control_after = make_control_law(
            integral_gain=integral_gain,
            proportional_gain=proportional_gain,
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
    # 6. Bank-angle robustness validation
    # --------------------------------------------------

    results = []
    histories = {}

    total_cases = (
        len(controller_configurations)
        * len(bank_commands_deg)
    )

    case_number = 0

    for controller in controller_configurations:

        controller_name = controller["name"]
        K_phi = controller["K_phi"]
        Ki = controller["Ki"]

        # ----------------------------------------------
        # Analytical stability screening
        # ----------------------------------------------

        stability = evaluate_stability(
            A=A,
            B=B,
            trim_state=trim_state,
            Kp=Kp,
            Kff=Kff,
            K_phi=K_phi,
            Ki=Ki
        )

        for bank_command_deg in bank_commands_deg:

            case_number += 1

            phi_target = np.deg2rad(
                bank_command_deg
            )

            print(
                f"\nTest case "
                f"{case_number}/{total_cases}"
            )

            print(f"Controller: {controller_name}")

            print(
                f"K_phi = {K_phi:.3f}, "
                f"Ki = {Ki:.3f}"
            )

            print(
                f"Bank-angle command: "
                f"{bank_command_deg:+.1f} deg"
            )

            result = {
                "controller": controller_name,
                "K_phi": K_phi,
                "Ki": Ki,
                "bank_command_deg": bank_command_deg,
                **stability
            }

            if not stability["stable"]:

                print(
                    "Rejected: failed stability screening."
                )

                result["status"] = "unstable"
                result["passed"] = False

                results.append(result)

                continue

            # ------------------------------------------
            # Nonlinear simulation
            # ------------------------------------------

            print(
                "Passed stability screening."
            )

            try:

                t, y = run_simulation(
                    proportional_gain=K_phi,
                    integral_gain=Ki,
                    phi_target=phi_target
                )

            except RuntimeError as error:

                print(
                    f"Simulation failed: {error}"
                )

                result["status"] = "simulation_failed"
                result["passed"] = False
                result["failure_message"] = str(error)

                results.append(result)

                continue

            # Check simulation output
            if (
                len(t) < 2
                or y.shape != (13, len(t))
                or not np.all(np.isfinite(y))
                or not np.all(np.isfinite(t))
                or np.any(np.diff(t) <= 0.0)
                or not np.isclose(
                    t[-1],
                    simulation_time,
                    rtol=0.0,
                    atol=1e-6
                )
            ):

                print(
                    "Rejected: incomplete or "
                    "invalid simulation."
                )

                result["status"] = (
                    "simulation_failed"
                )

                result["passed"] = False

                results.append(result)

                continue

            # ------------------------------------------
            # Extract state histories
            # ------------------------------------------

            phi_history = y[6, :]
            theta_history = y[7, :]

            p_history = y[9, :]
            q_history = y[10, :]
            r_history = y[11, :]

            eta_history = y[12, :]

            altitude_history = -y[2, :]

            airspeed_history = np.linalg.norm(
                y[3:6, :],
                axis=0
            )

            phi_commands = np.where(
                t < step_time,
                trim_state.phi,
                phi_target
            )

            phi_error = (
                phi_commands - phi_history
            )

            # ------------------------------------------
            # Step-response metrics
            # ------------------------------------------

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

            # ------------------------------------------
            # Final-window metrics
            # ------------------------------------------

            final_mask = (
                t >= simulation_time - 10.0
            )

            metrics["phi_variation"] = (
                np.rad2deg(
                    np.ptp(
                        phi_history[final_mask]
                    )
                )
            )

            metrics["max_final_window_error"] = (
                np.rad2deg(
                    np.max(
                        np.abs(
                            phi_error[final_mask]
                        )
                    )
                )
            )

            metrics["final_eta"] = (
                eta_history[-1]
            )

            metrics["eta_variation"] = np.ptp(
                eta_history[final_mask]
            )

            metrics["altitude_change"] = (
                altitude_history[-1]
                - altitude_history[0]
            )

            metrics["airspeed_change"] = (
                airspeed_history[-1]
                - airspeed_history[0]
            )

            # ------------------------------------------
            # Additional robustness metrics
            # ------------------------------------------

            # Actual magnitude of the commanded step
            step_amplitude_deg = abs(
                np.rad2deg(
                    phi_target - trim_state.phi
                )
            )

            metrics["step_amplitude_deg"] = (
                step_amplitude_deg
            )

            # Normalize tracking error by command magnitude
            metrics["normalized_iae_s"] = (
                metrics["iae"] / step_amplitude_deg
            )

            # Maximum absolute bank-angle error
            post_command_mask = t >= step_time

            metrics["max_bank_error_deg"] = (
                np.rad2deg(
                    np.max(
                        np.abs(
                            phi_error[post_command_mask]
                        )
                    )
                )
            )

            # Maximum altitude deviation from trim
            metrics["max_altitude_deviation_m"] = (
                np.max(
                    np.abs(
                        altitude_history
                        - altitude_history[0]
                    )
                )
            )

            # Maximum airspeed deviation from trim
            metrics["max_airspeed_deviation_m_s"] = (
                np.max(
                    np.abs(
                        airspeed_history
                        - airspeed_history[0]
                    )
                )
            )

            # Maximum actual body-axis roll rate
            metrics["max_actual_roll_rate_deg_s"] = (
                np.rad2deg(
                    np.max(
                        np.abs(p_history)
                    )
                )
            )

            # ------------------------------------------
            # Reconstruct controller command histories
            # ------------------------------------------

            # Euler-angle kinematic compensation
            kinematic_compensation_history = (
                np.tan(theta_history)
                * (
                    q_history * np.sin(phi_history)
                    + r_history * np.cos(phi_history)
                )
            )

            # Unconstrained roll-rate command
            p_raw_history = (
                K_phi * phi_error
                + Ki * eta_history
                - kinematic_compensation_history
            )

            # Initialize command histories
            p_cmd_history = []
            aileron_history = []

            for time, state_array in zip(
                t,
                y.T
            ):

                state = AircraftState.from_array(
                    state_array[:12]
                )

                integral_error = state_array[12]

                phi_cmd = (
                    trim_state.phi
                    if time < step_time
                    else phi_target
                )

                # Limited roll-rate command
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

                # Aileron command
                delta_a_cmd = roll_rate_controller(
                    p_command=p_cmd,
                    p_measured=state.p,
                    delta_a_trim=delta_a,
                    Kp=Kp,
                    Kff=Kff
                )

                # Store controller commands
                p_cmd_history.append(
                    p_cmd
                )

                aileron_history.append(
                    delta_a_cmd
                )       

            # Convert command histories to arrays
            p_cmd_history = np.asarray(
                p_cmd_history
            )

            aileron_history = np.asarray(
                aileron_history
            )

            # Verify reconstructed roll-rate commands
            expected_p_cmd_history = np.clip(
                p_raw_history,
                -p_limit,
                p_limit
            )

            np.testing.assert_allclose(
                p_cmd_history,
                expected_p_cmd_history,
                rtol=1e-8,
                atol=1e-10
            )

            # Maximum absolute aileron command
            metrics["max_aileron"] = (
                np.rad2deg(
                    np.max(
                        np.abs(aileron_history)
                    )   
                )
            )

            # ------------------------------------------
            # Saturation and control-effort metrics
            # ------------------------------------------

            saturation_metrics = (
                calculate_roll_rate_saturation_metrics(
                    t=t,
                    p_raw=p_raw_history,
                    p_cmd=p_cmd_history,
                    p_limit=p_limit,
                    step_time=step_time
                )
            )

            control_effort_metrics = (
                calculate_control_effort_metrics(
                    t=t,
                    delta_a_history=aileron_history,
                    delta_a_trim=delta_a,
                    step_time=step_time
                )
            )

            metrics.update(saturation_metrics)

            metrics.update(control_effort_metrics)

            # ------------------------------------------
            # Evaluate performance objectives
            # ------------------------------------------

            requirements = evaluate_requirements(
                metrics
            )

            result.update(metrics)

            result["passed"] = (
                requirements["passed"]
            )

            result["num_passed"] = (
                requirements["num_passed"]
            )

            result["num_requirements"] = (
                requirements["num_requirements"]
            )

            result["status"] = "completed"

            for name, passed in (
                requirements["checks"].items()
            ):

                result[f"pass_{name}"] = passed

            results.append(result)

            histories[
                (controller_name, bank_command_deg)
            ] = {
                "t": t,
                "y": y,
                "phi": phi_history,
                "phi_command": phi_commands,
                "phi_error": phi_error,
                "eta": eta_history,
                "aileron": aileron_history,
                "p_raw": p_raw_history,
                "p_cmd": p_cmd_history,
                "p": p_history,
                "altitude": altitude_history,
                "airspeed": airspeed_history
            }

            print(
                f"IAE: "
                f"{metrics['iae']:.4f} deg*s"
            )

            print(
                f"Normalized IAE: "
                f"{metrics['normalized_iae_s']:.4f} s"
            )

            print(
                f"Final bank error: "
                f"{metrics['final_error']:.5f} deg"
            )

            print(
                f"Overshoot: "
                f"{metrics['overshoot_percent']:.3f}%"
            )

            rise_time_text = (
                f"{metrics['rise_time']:.3f} s"
                if np.isfinite(metrics["rise_time"])
                else "Not reached"
            )

            settling_time_text = (
                f"{metrics['settling_time']:.3f} s"
                if np.isfinite(metrics["settling_time"])
                else "Not settled"
            )

            print(f"Rise time: {rise_time_text}")

            print(f"Settling time: {settling_time_text}")

            print(
                f"Roll-rate saturation duration: "
                f"{metrics['saturation_duration_s']:.3f} s"
            )

            print(
                f"Aileron control effort: "
                f"{metrics['aileron_control_effort_deg2_s']:.4f} deg^2*s"
            )

            print(
                f"Altitude change: "
                f"{metrics['altitude_change']:.3f} m"
            )

            print(
                f"Airspeed change: "
                f"{metrics['airspeed_change']:.3f} m/s"
            )

            print(
                f"Objectives satisfied: "
                f"{requirements['num_passed']}/"
                f"{requirements['num_requirements']}"
            )

    # --------------------------------------------------
    # 7. Robustness validation summary
    # --------------------------------------------------

    completed_results = [
        result
        for result in results
        if result["status"] == "completed"
    ]

    feasible_results = [
        result
        for result in completed_results
        if result["passed"]
    ]

    print("\nRoll-Attitude Robustness Summary")
    print("=" * 65)

    print(f"Total test cases: {len(results)}")

    print(
        f"Cases passing local stability screening: "
        f"{sum(r['stable'] for r in results)}"
    )

    print(
        f"Completed simulations: "
        f"{len(completed_results)}"
    )

    print(
        f"Cases satisfying all objectives: "
        f"{len(feasible_results)}"
    )

    # --------------------------------------------------
    # Individual test-case performance
    # --------------------------------------------------

    print("\nIndividual Test-Case Performance")
    print("=" * 120)

    print(
        f"{'Controller':<16}"
        f"{'Bank [deg]':>12}"
        f"{'Error [deg]':>14}"
        f"{'Norm IAE':>12}"
        f"{'OS [%]':>10}"
        f"{'Rise [s]':>10}"
        f"{'Settle [s]':>12}"
        f"{'Sat [s]':>10}"
        f"{'Objectives':>12}"
        f"{'Passed':>10}"
    )

    print("-" * 120)

    for result in completed_results:

        settling_text = (
            f"{result['settling_time']:.3f}"
            if np.isfinite(result["settling_time"])
            else "Not settled"
        )

        objectives_text = (
            f"{result['num_passed']}/"
            f"{result['num_requirements']}"
        )

        print(
            f"{result['controller']:<16}"
            f"{result['bank_command_deg']:>+12.1f}"
            f"{result['final_error']:>14.5f}"
            f"{result['normalized_iae_s']:>12.4f}"
            f"{result['overshoot_percent']:>10.3f}"
            f"{result['rise_time']:>10.3f}"
            f"{settling_text:>12}"
            f"{result['saturation_duration_s']:>10.3f}"
            f"{objectives_text:>12}"
            f"{str(result['passed']):>10}"
        )

    # --------------------------------------------------
    # Aggregate controller robustness
    # --------------------------------------------------

    print("\nAggregate Controller Performance")
    print("=" * 65)

    for controller in controller_configurations:

        controller_name = controller["name"]

        controller_results = [
            result
            for result in results
            if result["controller"] == controller_name
        ]

        valid_results = [
            result
            for result in controller_results
            if result["status"] == "completed"
        ]

        passed_cases = sum(
            result["passed"]
            for result in controller_results
        )

        print(f"\n{controller_name}")
        print("-" * 40)

        print(
            f"Completed cases: "
            f"{len(valid_results)}/"
            f"{len(controller_results)}"
        )

        print(
            f"Cases satisfying all objectives: "
            f"{passed_cases}/"
            f"{len(controller_results)}"
        )

        if not valid_results:

            print("No valid simulations.")

            continue

        mean_normalized_iae = np.mean([
            result["normalized_iae_s"]
            for result in valid_results
        ])

        worst_normalized_iae = max(
            result["normalized_iae_s"]
            for result in valid_results
        )

        worst_overshoot = max(
            result["overshoot_percent"]
            for result in valid_results
        )

        worst_saturation = max(
            result["saturation_duration_s"]
            for result in valid_results
        )

        worst_effort = max(
            result["aileron_control_effort_deg2_s"]
            for result in valid_results
        )

        worst_altitude_deviation = max(
            result["max_altitude_deviation_m"]
            for result in valid_results
        )

        print(
            f"Mean normalized IAE: "
            f"{mean_normalized_iae:.4f} s"
        )

        print(
            f"Worst normalized IAE: "
            f"{worst_normalized_iae:.4f} s"
        )

        print(
            f"Worst overshoot: "
            f"{worst_overshoot:.3f}%"
        )

        print(
            f"Maximum saturation duration: "
            f"{worst_saturation:.3f} s"
        )

        print(
            f"Maximum aileron control effort: "
            f"{worst_effort:.4f} deg^2*s"
        )

        print(
            f"Maximum altitude deviation: "
            f"{worst_altitude_deviation:.3f} m"
        )

        # Identify cases that did not pass
        failed_cases = [
            result
            for result in controller_results
            if not result["passed"]
        ]

        for result in failed_cases:

            print(
                f"  Failed case: "
                f"{result['bank_command_deg']:+.1f} deg"
            )

            if result["status"] == "completed":

                failed_objectives = [
                    key.removeprefix("pass_")
                    for key, value in result.items()
                    if key.startswith("pass_")
                    and not value
                ]

                print(
                    f"    Failed objectives: "
                    f"{', '.join(failed_objectives)}"
                )

            else:

                print(
                    f"    Status: {result['status']}"
                )

    # --------------------------------------------------
    # 8. Export robustness validation results
    # --------------------------------------------------

    project_root = (
        Path(__file__).resolve().parents[1]
    )

    output_directory = (
        project_root / "results"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_directory
        / "roll_attitude_pi_robustness.csv"
    )

    fieldnames = sorted({
        key
        for result in results
        for key in result.keys()
    })

    with open(
        output_path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(results)

    print(
        f"\nResults saved to: {output_path}"
    )

    # --------------------------------------------------
    # 9. Robustness validation plots
    # --------------------------------------------------

    controller_colors = {
        "Provisional": "tab:blue",
        "Alternative": "tab:orange",
        "Minimum IAE": "tab:green"
    }

    sorted_commands = sorted(bank_commands_deg)

    # Lookup individual simulation results
    result_lookup = {
        (
            result["controller"],
            result["bank_command_deg"]
        ): result
        for result in completed_results
    }

    # --------------------------------------------------
    # Figure 1: Bank-angle tracking
    # --------------------------------------------------

    fig1, axes1 = plt.subplots(
        4, 2,
        figsize=(15, 13),
        sharex=True,
        layout="constrained"
    )

    command_magnitudes = [
        5.0, 10.0, 20.0, 30.0
    ]

    for row, magnitude in enumerate(
        command_magnitudes
    ):

        for column, direction in enumerate(
            [1.0, -1.0]
        ):

            ax = axes1[row, column]

            bank_command_deg = (
                direction * magnitude
            )

            # Plot each controller
            for controller in controller_configurations:

                name = controller["name"]

                key = (name, bank_command_deg)

                if key not in histories:

                    continue

                history = histories[key]

                ax.plot(
                    history["t"],
                    np.rad2deg(history["phi"]),
                    color=controller_colors[name],
                    label=name
                )

            # Reference bank-angle command
            trim_bank_deg = np.rad2deg(
                trim_state.phi
            )

            ax.step(
                [0.0, step_time, simulation_time],
                [
                    trim_bank_deg,
                    bank_command_deg,
                    bank_command_deg
                ],
                where="post",
                color="gray",
                linestyle="--",
                label="Command"
            )

            # 2% settling tolerance
            tolerance_deg = (
                0.02
                * abs(
                    bank_command_deg
                    - trim_bank_deg
                )
            )

            ax.fill_between(
                [step_time, simulation_time],
                bank_command_deg - tolerance_deg,
                bank_command_deg + tolerance_deg,
                color="gray",
                alpha=0.15
            )

            ax.set_title(
                f"{bank_command_deg:+.0f} deg command"
            )

            ax.set_ylabel("Bank angle [deg]")

            ax.grid(True)

            ax.set_xlim(
                0.0,
                min(
                    simulation_time,
                    step_time + 40.0
                )
            )

    for ax in axes1[-1, :]:

        ax.set_xlabel("Time [s]")

    # Shared figure legend
    handles, labels = [], []

    for ax in axes1.flat:

        ax_handles, ax_labels = (
            ax.get_legend_handles_labels()
        )

        for handle, label in zip(
            ax_handles, ax_labels
        ):

            if label not in labels:

                handles.append(handle)
                labels.append(label)

    fig1.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4
    )

    fig1.suptitle(
        "Roll-Attitude PI Bank-Angle Tracking Validation"
    )

    # Helper function for plotting
    def plot_robustness_metric(
        ax,
        metric,
        title,
        ylabel
    ):

        for controller in controller_configurations:

            name = controller["name"]

            values = []

            for command in sorted_commands:

                result = result_lookup.get(
                    (name, command),
                    {}
                )

                value = result.get(
                    metric,
                    np.nan
                )

                if not np.isfinite(value):

                    value = np.nan

                values.append(value)

            commands = np.asarray(sorted_commands)
            metric_values = np.asarray(values)

            negative_mask = commands < 0.0
            positive_mask = commands > 0.0

            ax.plot(
                commands[negative_mask],
                metric_values[negative_mask],
                marker="o",
                color=controller_colors[name],
                label=name
            )

            ax.plot(
                commands[positive_mask],
                metric_values[positive_mask],
                marker="o",
                color=controller_colors[name]
            )

        ax.set_title(title)

        ax.set_xlabel(
            "Bank-angle command [deg]"
        )

        ax.set_ylabel(ylabel)

        ax.set_xticks(sorted_commands)

        ax.grid(True, alpha=0.4)

        ax.legend()

    # --------------------------------------------------
    # Figure 2: Tracking performance
    # --------------------------------------------------

    fig2, axes2 = plt.subplots(
        2, 3,
        figsize=(17, 9),
        layout="constrained"
    )

    performance_definitions = [

        (
            "iae",
            "Integrated Absolute Error",
            "IAE [deg*s]"
        ),

        (
            "normalized_iae_s",
            "Normalized Integrated Absolute Error",
            "Normalized IAE [s]"
        ),

        (
            "overshoot_percent",
            "Percentage Overshoot",
            "Overshoot [%]"
        ),

        (
            "rise_time",
            "Rise Time",
            "Time [s]"
        ),

        (
            "settling_time",
            "2% Settling Time",
            "Time [s]"
        ),

        (
            "max_final_window_error",
            "Maximum Final-Window Error",
            "Error [deg]"
        )
    ]

    for ax, definition in zip(
        axes2.flat,
        performance_definitions
    ):

        metric, title, ylabel = definition

        plot_robustness_metric(
            ax=ax,
            metric=metric,
            title=title,
            ylabel=ylabel
        )

    # Original performance objective thresholds
    objective_limits = {
        "overshoot_percent": 10.0,
        "rise_time": 5.0,
        "settling_time": 25.0,
        "max_final_window_error": 0.05
    }

    for ax, definition in zip(
        axes2.flat,
        performance_definitions
    ):

        metric = definition[0]

        if metric in objective_limits:

            ax.axhline(
                objective_limits[metric],
                color="red",
                linestyle="--",
                label="Objective limit"
            )

            ax.legend()

    fig2.suptitle(
        "Roll-Attitude PI Robustness: Tracking Performance"
    )

    # --------------------------------------------------
    # Figure 3: Saturation and control effort
    # --------------------------------------------------

    fig3, axes3 = plt.subplots(
        2, 3,
        figsize=(17, 9),
        layout="constrained"
    )

    diagnostic_definitions = [

        (
            "max_raw_roll_rate_deg_s",
            "Maximum Raw Roll-Rate Command",
            "Roll rate [deg/s]"
        ),

        (
            "max_actual_roll_rate_deg_s",
            "Maximum Actual Roll Rate",
            "Roll rate [deg/s]"
        ),

        (
            "saturation_duration_s",
            "Roll-Rate Saturation Duration",
            "Duration [s]"
        ),

        (
            "max_aileron",
            "Maximum Absolute Aileron Command",
            "Deflection [deg]"
        ),

        (
            "aileron_control_effort_deg2_s",
            "Integrated Squared Aileron Effort",
            "Control effort [deg^2*s]"
        ),

        (
            "rms_aileron_perturbation_deg",
            "RMS Aileron Perturbation",
            "Deflection [deg]"
        )
    ]

    for ax, definition in zip(
        axes3.flat,
        diagnostic_definitions
    ):

        metric, title, ylabel = definition

        plot_robustness_metric(
            ax=ax,
            metric=metric,
            title=title,
            ylabel=ylabel
        )

    # Command limit reference
    axes3[0, 0].axhline(
        np.rad2deg(p_limit),
        color="red",
        linestyle="--",
        label="Command limit"
    )

    axes3[0, 0].legend()

    # Use a physically meaningful scale for actual roll rate
    axes3[0, 1].ticklabel_format(
        axis="y",
        style="plain",
        useOffset=False
    )

    axes3[0, 1].set_ylim(bottom=0.0)

    fig3.suptitle(
        "Roll-Attitude PI Robustness: "
        "Saturation and Control Effort"
    )

    # --------------------------------------------------
    # Figure 4: Longitudinal coupling
    # --------------------------------------------------

    fig4, axes4 = plt.subplots(
        2, 2,
        figsize=(13, 9),
        layout="constrained"
    )

    coupling_definitions = [

        (
            "altitude_change",
            "Net Altitude Change",
            "Altitude change [m]"
        ),

        (
            "airspeed_change",
            "Net Airspeed Change",
            "Airspeed change [m/s]"
        ),

        (
            "max_altitude_deviation_m",
            "Maximum Altitude Deviation",
            "Altitude deviation [m]"
        ),

        (
            "max_airspeed_deviation_m_s",
            "Maximum Airspeed Deviation",
            "Airspeed deviation [m/s]"
        )
    ]

    for ax, definition in zip(
        axes4.flat,
        coupling_definitions
    ):

        metric, title, ylabel = definition

        plot_robustness_metric(
            ax=ax,
            metric=metric,
            title=title,
            ylabel=ylabel
        )

    axes4[0, 0].axhline(
        0.0,
        color="gray",
        linestyle="--"
    )

    axes4[0, 1].axhline(
        0.0,
        color="gray",
        linestyle="--"
    )

    fig4.suptitle(
        "Roll-Attitude PI Robustness: Longitudinal Coupling"
    )

    plt.show()

if __name__ == "__main__":
    main()