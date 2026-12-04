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


def plot_gain_heatmap(
    ax,
    results,
    proportional_gains,
    integral_gains,
    metric,
    title,
    colorbar_label,
    nominal_gains=(1.0, 0.1),
    cmap="viridis",
    value_format=".2f"
):
    """
    Plot a controller metric across the
    proportional-integral gain design space.
    """

    values = np.full(
        (
            len(integral_gains),
            len(proportional_gains)
        ),
        np.nan
    )

    for result in results:

        value = result.get(
            metric,
            np.nan
        )

        if not np.isfinite(value):
            continue

        row = integral_gains.index(
            result["Ki"]
        )

        column = proportional_gains.index(
            result["K_phi"]
        )

        values[row, column] = value

    image = ax.imshow(
        np.ma.masked_invalid(values),
        origin="lower",
        aspect="auto",
        cmap=cmap
    )

    ax.set_xticks(
        np.arange(len(proportional_gains))
    )

    ax.set_xticklabels([
        f"{gain:.2f}"
        for gain in proportional_gains
    ])

    ax.set_yticks(
        np.arange(len(integral_gains))
    )

    ax.set_yticklabels([
        f"{gain:.3f}"
        for gain in integral_gains
    ])

    ax.set_xlabel("K_phi [1/s]")
    ax.set_ylabel("Ki [1/s²]")

    ax.set_title(title)

    # Annotate each design point
    for row in range(values.shape[0]):

        for column in range(values.shape[1]):

            value = values[row, column]

            if np.isfinite(value):

                normalized = image.norm(value)

                rgba = image.cmap(normalized)

                luminance = (
                    0.2126 * rgba[0]
                    + 0.7152 * rgba[1]
                    + 0.0722 * rgba[2]
                )

                text_color = (
                    "black"
                    if luminance > 0.5
                    else "white"
                )

                text = format(
                    value,
                    value_format
                )

            else:

                text = "—"
                text_color = "black"

            ax.text(
                column,
                row,
                text,
                ha="center",
                va="center",
                color=text_color,
                fontsize=8
            )

    # Highlight nominal controller
    nominal_K_phi, nominal_Ki = nominal_gains

    if (
        nominal_K_phi in proportional_gains
        and nominal_Ki in integral_gains
    ):

        row = integral_gains.index(
            nominal_Ki
        )

        column = proportional_gains.index(
            nominal_K_phi
        )

        rectangle = plt.Rectangle(
            (
                column - 0.5,
                row - 0.5
            ),
            1.0,
            1.0,
            fill=False,
            edgecolor="red",
            linewidth=2.0
        )

        ax.add_patch(rectangle)

    plt.colorbar(
        image,
        ax=ax,
        label=colorbar_label
    )

    return values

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

    proportional_gains = [
        1.50,
        1.75,
        2.00,
        2.25,
        2.50,
        2.75,
        3.00
    ]

    integral_gains = [
        0.100,
        0.125,
        0.150,
        0.175,
        0.200,
        0.225,
        0.250,
        0.300
    ]

    # original nominal controller gains
    nominal_K_phi = 1.0
    nominal_Ki = 0.1

    # leading controller from previous gain study
    previous_best_K_phi = 2.0
    previous_best_Ki = 0.200

    # roll-rate command limit
    p_limit = np.deg2rad(20.0)

    print("\nRoll-Attitude PI Gain Refinement Study")
    print("------------------------------------")

    print(f"Kp: {Kp:.6f} s")
    print(f"Kff: {Kff:.6f} s")

    print(f"Nominal K_phi: {nominal_K_phi:.6f} 1/s")
    print(f"Nominal Ki: {nominal_Ki:.6f} 1/s^2")

    print(f"Proportional gains: {proportional_gains}")
    print(f"Integral gains: {integral_gains}")

    print(
        f"Total candidates: "
        f"{len(proportional_gains) * len(integral_gains)}"
    )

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

    def run_simulation(proportional_gain, integral_gain):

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
    # Nominal PI controller simulation
    # --------------------------------------------------

    print("\nSimulating nominal PI controller.")

    t_nominal, y_nominal = run_simulation(
        proportional_gain=nominal_K_phi,
        integral_gain=nominal_Ki
    )   

    # Extract nominal state histories
    phi_nominal = y_nominal[6, :]
    eta_nominal = y_nominal[12, :]

    # Construct nominal command history
    phi_commands_nominal = np.where(
        t_nominal < step_time,
        trim_state.phi,
        phi_target
    )

    # Calculate nominal bank-angle error
    phi_error_nominal = (
        phi_commands_nominal - phi_nominal
    )

    # Reconstruct nominal aileron commands
    aileron_nominal = []

    for time, state_array in zip(
        t_nominal,
        y_nominal.T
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

        p_cmd = roll_attitude_controller(
            phi_command=phi_cmd,
            phi_measured=state.phi,
            K_phi=nominal_K_phi,
            Ki=nominal_Ki,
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

        aileron_nominal.append(
            delta_a_cmd
        )

    aileron_nominal = np.asarray(
        aileron_nominal
    )

    # Store nominal controller histories
    nominal_history = {
        "t": t_nominal,
        "y": y_nominal,
        "phi": phi_nominal,
        "phi_error": phi_error_nominal,
        "eta": eta_nominal,
        "aileron": aileron_nominal
    }

    # --------------------------------------------------
    # Combined PI gain study
    # --------------------------------------------------

    results = []

    histories = {}

    total_candidates = (
        len(proportional_gains)
        * len(integral_gains)
    )

    candidate_number = 0

    for K_phi in proportional_gains:

        for Ki in integral_gains:

            candidate_number += 1

            print(
                f"\nCandidate "
                f"{candidate_number}/{total_candidates}"
            )

            print(
                f"K_phi = {K_phi:.3f}, "
                f"Ki = {Ki:.3f}"
            )

            # ------------------------------------------
            # Analytical stability screening
            # ------------------------------------------

            stability = evaluate_stability(
                A=A,
                B=B,
                trim_state=trim_state,
                Kp=Kp,
                Kff=Kff,
                K_phi=K_phi,
                Ki=Ki
            )

            result = {
                "K_phi": K_phi,
                "Ki": Ki,
                **stability
            }

            if not stability["stable"]:

                print(
                    "Rejected: failed stability "
                    "screening."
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

            t, y = run_simulation(
                proportional_gain=K_phi,
                integral_gain=Ki
            )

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

            histories[(K_phi, Ki)] = {
                "t": t,
                "y": y,
                "phi": phi_history,
                "phi_error": phi_error,
                "eta": eta_history,
                "aileron": aileron_history,
                "p_raw": p_raw_history,
                "p_cmd": p_cmd_history
            }

            print(
                f"IAE: {metrics['iae']:.4f} deg*s"
            )

            print(
                f"Overshoot: "
                f"{metrics['overshoot_percent']:.3f}%"
            )

            print(
                f"Settling time: "
                f"{metrics['settling_time']:.3f} s"
            )

            print(
                f"Roll-rate saturation duration: "
                f"{metrics['saturation_duration_s']:.3f} s"
            )

            print(
                f"Maximum raw roll-rate command: "
                f"{metrics['max_raw_roll_rate_deg_s']:.3f} deg/s"
            )

            print(
                f"Aileron control effort: "
                f"{metrics['aileron_control_effort_deg2_s']:.4f} deg^2*s"
            )

            print(
                f"Objectives satisfied: "
                f"{requirements['num_passed']}/"
                f"{requirements['num_requirements']}"
            )

    # --------------------------------------------------
    # Rank candidate controllers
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

    # Rank feasible candidates by minimum IAE
    feasible_results.sort(
        key=lambda result: result["iae"]
    )

    # Rank all completed candidates by:
    # 1. Number of objectives satisfied
    # 2. Integrated absolute error
    ranked_results = sorted(
        completed_results,
        key=lambda result: (
            -result["num_passed"],
            result["iae"]
        )
    )

    print("\nPI Gain Refinement Study Summary")
    print("=" * 65)

    print(
        f"Total candidates: "
        f"{len(results)}"
    )

    print(
        f"Analytically stable candidates: "
        f"{sum(r['stable'] for r in results)}"
    )

    print(
        f"Completed simulations: "
        f"{len(completed_results)}"
    )

    print(
        f"Feasible candidates: "
        f"{len(feasible_results)}"
    )

    # --------------------------------------------------
    # Print ranked performance table
    # --------------------------------------------------

    print("\nRanked Controller Performance")
    print("=" * 136)

    print(
        f"{'K_phi':>8}"
        f"{'Ki':>8}"
        f"{'Error [deg]':>14}"
        f"{'IAE':>12}"
        f"{'OS [%]':>12}"
        f"{'Rise [s]':>12}"
        f"{'Settle [s]':>14}"
        f"{'Sat [s]':>12}"
        f"{'Effort':>12}"
        f"{'Objectives':>14}"
        f"{'Feasible':>12}"
    )

    print("-" * 136)

    for result in ranked_results:

        settling_text = (
            f"{result['settling_time']:.3f}"
            if np.isfinite(
                result["settling_time"]
            )
            else "Not settled"
        )

        objectives_text = (
            f"{result['num_passed']}/"
            f"{result['num_requirements']}"
        )

        print(
            f"{result['K_phi']:>8.3f}"
            f"{result['Ki']:>8.3f}"
            f"{result['final_error']:>14.5f}"
            f"{result['iae']:>12.4f}"
            f"{result['overshoot_percent']:>12.3f}"
            f"{result['rise_time']:>12.3f}"
            f"{settling_text:>14}"
            f"{result['saturation_duration_s']:>12.3f}"
            f"{result['aileron_control_effort_deg2_s']:>12.4f}"
            f"{objectives_text:>14}"
            f"{str(result['passed']):>12}"
        )

    # --------------------------------------------------
    # Identify leading candidate
    # --------------------------------------------------

    if feasible_results:

        best_result = feasible_results[0]

        print(
            "\nBest feasible controller "
            "(minimum IAE)"
        )

    elif ranked_results:

        best_result = ranked_results[0]

        print(
            "\nNo controller satisfied all "
            "performance objectives."
        )

        print(
            "Leading candidate for "
            "further investigation:"
        )

    else:

        best_result = None

        print(
            "\nNo valid nonlinear simulations."
        )

    if best_result is not None:

        print(
            f"K_phi: "
            f"{best_result['K_phi']:.3f}"
        )

        print(
            f"Ki: "
            f"{best_result['Ki']:.3f}"
        )

        print(
            f"IAE: "
            f"{best_result['iae']:.4f} deg*s"
        )

        print(
            f"Overshoot: "
            f"{best_result['overshoot_percent']:.3f}%"
        )

        print(
            f"Settling time: "
            f"{best_result['settling_time']:.3f} s"
        )

        print(
            f"Dominant lateral real part: "
            f"{best_result['dominant_real']:.6f}"
        )

        print(
            f"Maximum aileron command: "
            f"{best_result['max_aileron']:.4f} deg"
        )

        print("\nRoll-rate command saturation")
        print("-" * 40)

        print(
            f"Maximum raw roll-rate command: "
            f"{best_result['max_raw_roll_rate_deg_s']:.4f} deg/s"
        )

        print(
            f"Maximum limited roll-rate command: "
            f"{best_result['max_commanded_roll_rate_deg_s']:.4f} deg/s"
        )

        print(
            f"Saturation duration: "
            f"{best_result['saturation_duration_s']:.4f} s"
        )

        print(
            f"Saturation percentage: "
            f"{best_result['saturation_percentage']:.4f}%"
        )

        print(
            f"Maximum saturation excess: "
            f"{best_result['max_saturation_excess_deg_s']:.4f} deg/s"
        )

        print("\nAileron control effort")
        print("-" * 40)

        print(
            f"Integrated squared control effort: "
            f"{best_result['aileron_control_effort_deg2_s']:.4f} deg^2*s"
        )

        print(
            f"RMS aileron perturbation: "
            f"{best_result['rms_aileron_perturbation_deg']:.4f} deg"
        )

    # --------------------------------------------------
    # Export gain-study results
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
        / "roll_attitude_pi_gain_refinement.csv"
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
    # Plot controller performance heatmaps
    # --------------------------------------------------

    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 10),
        layout="constrained"
    )

    heatmap_definitions = [

        (
            "dominant_real",
            "Dominant Lateral Eigenvalue",
            "Real part [1/s]",
            ".3f"
        ),

        (
            "iae",
            "Integrated Absolute Error",
            "IAE [deg*s]",
            ".1f"
        ),

        (
            "overshoot_percent",
            "Percentage Overshoot",
            "Overshoot [%]",
            ".1f"
        ),

        (
            "settling_time",
            "2% Settling Time",
            "Time [s]",
            ".1f"
        ),

        (
            "max_final_window_error",
            "Maximum Final-Window Error",
            "Error [deg]",
            ".2e"
        ),

        (
            "max_aileron",
            "Maximum Aileron Command",
            "Deflection [deg]",
            ".2f"
        )
    ]

    for ax, definition in zip(
        axes.flat,
        heatmap_definitions
    ):

        metric, title, label, fmt = (
            definition
        )

        plot_gain_heatmap(
            ax=ax,
            results=results,
            proportional_gains=(
                proportional_gains
            ),
            integral_gains=integral_gains,
            metric=metric,
            title=title,
            colorbar_label=label,
            nominal_gains=(
                previous_best_K_phi,
                previous_best_Ki
            ),
            cmap="viridis",
            value_format=fmt
        )

    fig.suptitle(
        "Roll-Attitude PI Controller Gain Refinement Study\n"
        "Red outline: Previous leading controller"
    )

    # --------------------------------------------------
    # Plot saturation and control-effort heatmaps
    # --------------------------------------------------

    fig4, axes4 = plt.subplots(
        2, 3,
        figsize=(18, 10),
        layout="constrained"
    )

    diagnostic_heatmap_definitions = [

        (
            "max_raw_roll_rate_deg_s",
            "Maximum Raw Roll-Rate Command",
            "Roll rate [deg/s]",
            ".2f"
        ),

        (
            "saturation_duration_s",
            "Roll-Rate Saturation Duration",
            "Duration [s]",
            ".3f"
        ),

        (
            "saturation_percentage",
            "Roll-Rate Saturation Percentage",
            "Saturation [%]",
            ".3f"
        ),

        (
            "max_saturation_excess_deg_s",
            "Maximum Saturation Excess",
            "Roll rate [deg/s]",
            ".2f"
        ),

        (
            "aileron_control_effort_deg2_s",
            "Integrated Squared Aileron Effort",
            "Control effort [deg^2*s]",
            ".3f"
        ),

        (
            "rms_aileron_perturbation_deg",
            "RMS Aileron Perturbation",
            "Deflection [deg]",
            ".3f"
        )
    ]

    for ax, definition in zip(
        axes4.flat,
        diagnostic_heatmap_definitions
    ):

        metric, title, label, fmt = (
            definition
        )

        plot_gain_heatmap(
            ax=ax,
            results=results,
            proportional_gains=(
                proportional_gains
            ),
            integral_gains=integral_gains,
            metric=metric,
            title=title,
            colorbar_label=label,
            nominal_gains=(
                previous_best_K_phi,
                previous_best_Ki
            ),
            cmap="viridis",
            value_format=fmt
        )

    fig4.suptitle(
        "Roll-Attitude PI Controller Diagnostic Trade Study\n"
        "Red outline: Previous leading controller"
    )

    # --------------------------------------------------
    # Plot feasible controller design region
    # --------------------------------------------------

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    feasibility = np.zeros(
        (
            len(integral_gains),
            len(proportional_gains)
        )
    )

    for result in results:

        row = integral_gains.index(
            result["Ki"]
        )

        column = proportional_gains.index(
            result["K_phi"]
        )

        if not result["stable"]:

            feasibility[row, column] = 0

        elif result["status"] != "completed":

            feasibility[row, column] = 1

        elif not result["passed"]:

            feasibility[row, column] = 2

        else:

            feasibility[row, column] = 3

    feasibility_cmap = ListedColormap([
        "firebrick",
        "gray",
        "goldenrod",
        "seagreen"
    ])

    fig2, ax2 = plt.subplots(
        figsize=(9, 7)
    )

    ax2.imshow(
        feasibility,
        origin="lower",
        aspect="auto",
        cmap=feasibility_cmap,
        vmin=-0.5,
        vmax=3.5
    )

    ax2.set_xticks(
        np.arange(len(proportional_gains))
    )

    ax2.set_xticklabels([
        f"{gain:.2f}"
        for gain in proportional_gains
    ])

    ax2.set_yticks(
        np.arange(len(integral_gains))
    )

    ax2.set_yticklabels([
        f"{gain:.3f}"
        for gain in integral_gains
    ])

    ax2.set_xlabel("K_phi [1/s]")
    ax2.set_ylabel("Ki [1/s²]")

    ax2.set_title(
        "Feasible PI Controller Design Region"
    )

    # Annotate completed candidates
    for result in completed_results:

        row = integral_gains.index(
            result["Ki"]
        )

        column = proportional_gains.index(
            result["K_phi"]
        )

        ax2.text(
            column,
            row,
            (
                f"{result['num_passed']}/"
                f"{result['num_requirements']}"
            ),
            ha="center",
            va="center",
            color="white"
        )

    legend_handles = [

        Patch(
            color="firebrick",
            label="Unstable"
        ),

        Patch(
            color="gray",
            label="Simulation failed"
        ),

        Patch(
            color="goldenrod",
            label="Stable, objectives not met"
        ),

        Patch(
            color="seagreen",
            label="Feasible"
        )
    ]

    ax2.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2
    )

    fig2.tight_layout()

    # --------------------------------------------------
    # Compare leading and nominal controllers
    # --------------------------------------------------

    if best_result is not None:

        nominal_key = (
            nominal_K_phi,
            nominal_Ki
        )

        best_key = (
            best_result["K_phi"],
            best_result["Ki"]
        )

        comparison_keys = [nominal_key]

        if best_key != nominal_key:

            comparison_keys.append(
                best_key
            )          

        fig3, axes3 = plt.subplots(
            4, 1,
            figsize=(12, 12),
            sharex=True
        )

        for key in comparison_keys:

            #history = histories[key]

            if key == nominal_key:

                history = nominal_history

            else:

                history = histories[key]

            t = history["t"]

            controller_name = (
                "Nominal"
                if key == nominal_key
                else "Leading candidate"
            )

            label = (
                f"{controller_name}: "
                f"K_phi={key[0]:.2f}, "
                f"Ki={key[1]:.3f}"
            )

            axes3[0].plot(
                t,
                np.rad2deg(history["phi"]),
                label=label
            )

            axes3[1].plot(
                t,
                np.rad2deg(
                    history["phi_error"]
                ),
                label=label
            )

            axes3[2].plot(
                t,
                history["eta"],
                label=label
            )

            axes3[3].plot(
                t,
                np.rad2deg(
                    history["aileron"]
                ),
                label=label
            )

        # Reference command
        t_reference = histories[best_key]["t"]

        phi_reference = np.where(
            t_reference < step_time,
            trim_state.phi,
            phi_target
        )

        axes3[0].plot(
            t_reference,
            np.rad2deg(phi_reference),
            "--",
            color="gray",
            label="Command"
        )

        # Settling tolerance band
        settling_tolerance = (
            0.02
            * abs(
                phi_target - trim_state.phi
            )
        )

        axes3[0].fill_between(
            [step_time, simulation_time],
            np.rad2deg(
                phi_target - settling_tolerance
            ),
            np.rad2deg(
                phi_target + settling_tolerance
            ),
            color="gray",
            alpha=0.15,
            label="2% settling band"
        )

        axes3[1].axhline(
            0.0,
            color="gray",
            linestyle="--"
        )

        axes3[0].set_title(
            "Nominal vs Leading PI Controller"
        )

        axes3[0].set_ylabel(
            "Bank angle [deg]"
        )

        axes3[1].set_ylabel(
            "Bank-angle error [deg]"
        )

        axes3[2].set_ylabel(
            "Integral error [rad*s]"
        )

        axes3[3].set_ylabel(
            "Aileron command [deg]"
        )

        axes3[3].set_xlabel(
            "Time [s]"
        )

        for ax in axes3:

            ax.grid(True)
            ax.legend()

        axes3[0].set_xlim(
            0.0,
            simulation_time
        )

        fig3.tight_layout()

        # ----------------------------------------------
        # Leading controller command diagnostics
        # ----------------------------------------------

        leading_history = histories[best_key]

        t_leading = leading_history["t"]

        p_raw_leading = leading_history["p_raw"]

        p_cmd_leading = leading_history["p_cmd"]

        p_measured_leading = (
            leading_history["y"][9, :]
        )

        aileron_leading = (
            leading_history["aileron"]
        )

        eta_leading = (
            leading_history["eta"]
        )

        # Identify roll-rate command saturation
        saturation_mask = (
            np.abs(p_raw_leading)
            > p_limit + 1e-8
        )

        # Aileron perturbation relative to trim
        aileron_perturbation = (
            aileron_leading - delta_a
        )

        fig5, axes5 = plt.subplots(
            4, 1,
            figsize=(12, 12),
            sharex=True,
            layout="constrained"
        )

        # ----------------------------------------------
        # Raw and limited roll-rate commands
        # ----------------------------------------------

        axes5[0].plot(
            t_leading,
            np.rad2deg(p_raw_leading),
            label="Raw roll-rate command"
        )

        axes5[0].plot(
            t_leading,
            np.rad2deg(p_cmd_leading),
            linestyle="--",
            label="Limited roll-rate command"
        )

        axes5[0].axhline(
            np.rad2deg(p_limit),
            color="red",
            linestyle=":",
            label="Roll-rate command limits"
        )

        axes5[0].axhline(
            -np.rad2deg(p_limit),
            color="red",
            linestyle=":"
        )

        axes5[0].fill_between(
            t_leading,
            np.rad2deg(p_raw_leading),
            np.rad2deg(p_cmd_leading),
            where=saturation_mask,
            color="red",
            alpha=0.20,
            label="Command saturation"
        )

        axes5[0].set_ylabel(
            "Roll rate [deg/s]"
        )

        axes5[0].set_title(
            "Roll-Rate Command Saturation"
        )

        # ----------------------------------------------
        # Inner-loop roll-rate tracking
        # ----------------------------------------------

        axes5[1].plot(
            t_leading,
            np.rad2deg(p_cmd_leading),
            linestyle="--",
            label="Commanded roll rate"
        )

        axes5[1].plot(
            t_leading,
            np.rad2deg(p_measured_leading),
            label="Actual roll rate"
        )

        axes5[1].set_ylabel(
            "Roll rate [deg/s]"
        )

        axes5[1].set_title(
            "Inner-Loop Roll-Rate Tracking"
        )

        # ----------------------------------------------
        # Integral-error history
        # ----------------------------------------------

        axes5[2].plot(
            t_leading,
            eta_leading,
            label="Integral error"
        )

        axes5[2].set_ylabel(
            "Integral error [rad*s]"
        )

        axes5[2].set_title(
            "Outer-Loop Integral State"
        )

        # ----------------------------------------------
        # Aileron control activity
        # ----------------------------------------------

        axes5[3].plot(
            t_leading,
            np.rad2deg(
                aileron_perturbation
            ),
            label="Aileron perturbation"
        )

        axes5[3].axhline(
            0.0,
            color="gray",
            linestyle="--",
            label="Trim deflection"
        )

        axes5[3].set_ylabel(
            "Deflection [deg]"
        )

        axes5[3].set_xlabel(
            "Time [s]"
        )

        axes5[3].set_title(
            "Aileron Control Activity Relative to Trim"
        )

        # ----------------------------------------------
        # Figure formatting
        # ----------------------------------------------

        for ax in axes5:

            ax.axvline(
                step_time,
                color="gray",
                linestyle=":",
                alpha=0.7
            )

            ax.grid(True)

            ax.legend()

        axes5[0].set_xlim(
            0.0,
            min(
                simulation_time,
                step_time + 15.0
            )
        )

        fig5.suptitle(
            "Leading PI Controller Command Diagnostics\n"
            f"K_phi={best_key[0]:.2f} 1/s, "
            f"Ki={best_key[1]:.3f} 1/s^2"
        )

    plt.show()

if __name__ == "__main__":
    main()




