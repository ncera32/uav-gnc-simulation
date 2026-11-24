import numpy as np
import matplotlib.pyplot as plt

from src.aircraft import AircraftParameters
from src.trim import solve_full_trim, full_trim_state
from src.linearization import aircraft_state_jacobian, aircraft_control_jacobian
from src.integrator import integrate_aircraft_closed_loop
from src.controllers import roll_rate_controller, roll_attitude_controller
from src.state import AircraftState

def main():

    # ------------------------------
    # Initialize aircraft
    # ------------------------------

    aircraft = AircraftParameters()

    Va = 25.0
    altitude = 500.0

    trim_result = solve_full_trim(
        Va = Va,
        altitude = altitude,
        aircraft = aircraft
    )

    if not trim_result.success:
        raise RuntimeError("Trim solver failed.")
    
    alpha, phi, delta_e, delta_a, delta_r, delta_t = (
        trim_result.x
    )

    trim_state = full_trim_state(
        Va = Va,
        altitude = altitude,
        alpha = alpha,
        phi = phi
    )

    # ------------------------------------
    # Calculate Inner-loop Gain
    # ------------------------------------

    A = aircraft_state_jacobian(
        state = trim_state,
        delta_e = delta_e,
        delta_a = delta_a,
        delta_r = delta_r,
        delta_t = delta_t,
        aircraft = aircraft
    )

    B = aircraft_control_jacobian(
        state = trim_state,
        delta_e = delta_e,
        delta_a = delta_a,
        delta_r = delta_r,
        delta_t = delta_t,
        aircraft = aircraft
    )

    desired_roll_rate_pole = -25.0

    Kp = (
        A[9,9] - desired_roll_rate_pole
    ) / B[9,1]

    K_phi = 1.0

    Kff = -A[9, 9] / B[9, 1]

    print("\nCascaded Roll Controller")
    print("--------------------------")
    print(f"Inner-loop gain Kp: {Kp:.6f} s")
    print(f"Outer-loop gain K_phi: {K_phi:.3f} 1/s")
    print(f"Feedforward gain Kff: {Kff:.6f} s")

    # ------------------------------------
    # Define bank-angle command
    # ------------------------------------

    def phi_command(t):

        if t < 1.0:
            return trim_state.phi
        
        return np.deg2rad(10.0)
    
    # -------------------------------------
    # Defining Cascaded Control Law
    # -------------------------------------
    
    #def control_law(t, state):
        
        phi_cmd = phi_command(t)

        # Outer-loop: bank angle error -> roll-rate command
        p_cmd = roll_attitude_controller(
            phi_command = phi_cmd,
            phi_measured = state.phi,
            K_phi = K_phi
        )

        # Inner-loop: roll-rate error -> aileron command
        delta_a_cmd = roll_rate_controller(
            p_command = p_cmd,
            p_measured = state.p,
            delta_a_trim = delta_a,
            Kp = Kp,
            Kff = Kff
        )

        return(
            delta_e,
            delta_a_cmd,
            delta_r,
            delta_t
        )
    
    def make_control_law(Kff_value):

        def control_law(t, state):

            phi_cmd = phi_command(t)

            p_cmd = roll_attitude_controller(
                phi_command=phi_cmd,
                phi_measured=state.phi,
                K_phi=K_phi
            )

            delta_a_cmd = roll_rate_controller(
                p_command=p_cmd,
                p_measured=state.p,
                delta_a_trim=delta_a,
                Kp=Kp,
                Kff=Kff_value
            )

            return (
                delta_e,
                delta_a_cmd,
                delta_r,
                delta_t
            )

        return control_law
    
    # ------------------------------------
    # Create two controller instances
    # ------------------------------------

    control_law_baseline = make_control_law(
        Kff_value=0.0
    )

    control_law_feedforward = make_control_law(
        Kff_value=Kff
    )
    
    # -------------------------------------
    # Run bank-angle command simulation
    # -------------------------------------

    t_span = (0.0, 12.0)

    t_eval = np.linspace(
        t_span[0],
        t_span[1],
        1201
    )

    baseline = integrate_aircraft_closed_loop(
        initial_state=trim_state,
        control_law=control_law_baseline,
        aircraft=aircraft,
        t_span=t_span,
        t_eval=t_eval
    )

    feedforward = integrate_aircraft_closed_loop(
        initial_state=trim_state,
        control_law=control_law_feedforward,
        aircraft=aircraft,
        t_span=t_span,
        t_eval=t_eval
    )

    if not baseline.success:
        raise RuntimeError(
            f"Baseline integration failed: {baseline.message}"
        )

    if not feedforward.success:
        raise RuntimeError(
            f"Feedforward integration failed: {feedforward.message}"
        )

    #solution = integrate_aircraft_closed_loop(
    #    initial_state = trim_state,
    #    control_law = control_law,
    #    aircraft = aircraft,
    #    t_span = t_span,
    #    t_eval = t_eval
    #)

    #if not solution.success:
    #    raise RuntimeError(
    #        f"Integration failed: {solution.message}"
    #    )
    
    # -----------------------------------------
    # Reconstruct Controller Outputs
    # -----------------------------------------

    phi_commands = np.array([
        phi_command(t)
        for t in t_eval
    ])

    def calculate_p_commands(solution):

        p_commands = []

        for t, phi_measured in zip(
            solution.t,
            solution.y[6, :]
        ):

            p_cmd = roll_attitude_controller(
                phi_command=phi_command(t),
                phi_measured=phi_measured,
                K_phi=K_phi
            )

            p_commands.append(p_cmd)

        return np.asarray(p_commands)

    p_commands_baseline = calculate_p_commands(
        baseline
    )

    p_commands_feedforward = calculate_p_commands(
        feedforward
    )

    def calculate_aileron_commands(
        solution,
        control_law
    ):

        commands = []

        for t, state_array in zip(
            solution.t,
            solution.y.T
        ):

            state = AircraftState.from_array(
                state_array
            )

            _, delta_a_cmd, _, _ = control_law(
                t,
                state
            )

            commands.append(delta_a_cmd)

        return np.asarray(commands)

    aileron_baseline = calculate_aileron_commands(
        baseline,
        control_law_baseline
    )

    aileron_feedforward = calculate_aileron_commands(
        feedforward,
        control_law_feedforward
    )


    #phi_commands = []
    #p_commands = []
    #aileron_commands = []

    #for t, state_array in zip(
    #   solution.t,
    #    solution.y.T
    #):
        
    #    state_phi = state_array[6]
    #    state_p = state_array[9]

    #    phi_cmd = phi_command(t)

    #    p_cmd = roll_attitude_controller(
    #        phi_command = phi_cmd,
    #        phi_measured = state_phi,
    #        K_phi = K_phi
    #    )

    #    delta_a_cmd = roll_rate_controller(
    #        p_command = p_cmd,
    #        p_measured = state_p,
    #        delta_a_trim = delta_a,
    #        Kp = Kp,
    #        Kff = Kff
    #    )

    #    phi_commands.append(phi_cmd)
    #    p_commands.append(p_cmd)
    #    aileron_commands.append(delta_a_cmd)

    #phi_commands = np.asarray(phi_commands)
    #p_commands = np.asarray(p_commands)
    #aileron_commands = np.asarray(aileron_commands)

    # ----------------------------------
    # Plot Comparison
    # ----------------------------------

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 10),
        sharex=True
    )

    # Bank-angle tracking
    axes[0].plot(
        baseline.t,
        np.rad2deg(baseline.y[6, :]),
        label="Baseline (P only)",
        linewidth=2
    )

    axes[0].plot(
        feedforward.t,
        np.rad2deg(feedforward.y[6, :]),
        label="P + feedforward",
        linewidth=2
    )

    axes[0].plot(
        t_eval,
        np.rad2deg(phi_commands),
        "--",
        label="Bank-angle command",
        color="gray"
    )

    axes[0].set_ylabel("Bank angle [deg]")
    axes[0].set_title(
        "Roll-Attitude Control: Feedforward Comparison"
    )
    axes[0].grid(True)
    axes[0].legend()

    # Roll-rate tracking
    axes[1].plot(
        baseline.t,
        np.rad2deg(baseline.y[9, :]),
        label="Actual roll rate: P only"
    )

    axes[1].plot(
        feedforward.t,
        np.rad2deg(feedforward.y[9, :]),
        label="Actual roll rate: P + FF"
    )

    axes[1].plot(
        feedforward.t,
        np.rad2deg(p_commands_feedforward),
        "--",
        label="Commanded roll rate: P + FF"
    )

    axes[1].set_ylabel("Roll rate [deg/s]")
    axes[1].grid(True)
    axes[1].legend()

    # Aileron deflection
    axes[2].plot(
        baseline.t,
        np.rad2deg(aileron_baseline),
        label="P only"
    )

    axes[2].plot(
        feedforward.t,
        np.rad2deg(aileron_feedforward),
        label="P + feedforward"
    )

    axes[2].axhline(
        np.rad2deg(delta_a),
        color="gray",
        linestyle="--",
        label="Trim aileron"
    )

    axes[2].set_ylabel("Aileron [deg]")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid(True)
    axes[2].legend()

    #fig, axes = plt.subplots(
    #    3, 1, 
    #    figsize = (10, 10),
    #    sharex = True
    #)

    # Bank-angle tracking
    #axes[0].plot(
    #    solution.t,
    #    np.rad2deg(solution.y[6, :]),
    #    label = "Actual Bank Angle",
    #    linewidth = 2
    #)

    #axes[0].plot(
    #    solution.t,
    #    np.rad2deg(phi_commands),
    #    "--",
    #    label = "Commanded Bank Angle"
    #)

    #axes[0].set_ylabel("Bank Angle [deg]")
    #axes[0].set_title("Cascaded Roll Attitude Control")
    #axes[0].grid(True)
    #axes[0].legend()

    # Roll rate tracking
    #axes[1].plot(
    #    solution.t,
    #    np.rad2deg(solution.y[9, :]),
    #    label = "Actual Roll Rate",
    #    linewidth = 2
    #)

    #axes[1].plot(
    #    solution.t,
    #    np.rad2deg(p_commands),
    #    "--",
    #    label = "Commanded Roll Rate"
    #)

    #axes[1].set_ylabel("Roll Rate [deg/s]")
    #axes[1].grid(True)
    #axes[1].legend()

    # Aileron Deflection 
    #axes[2].plot(
    #    solution.t,
    #    np.rad2deg(aileron_commands),
    #    label="Aileron command",
    #    linewidth=2
    #)

    #axes[2].axhline(
    #    np.rad2deg(delta_a),
    #    color="gray",
    #    linestyle="--",
    #    label="Trim aileron"
    #)

    #axes[2].set_ylabel("Aileron [deg]")
    #axes[2].set_xlabel("Time [s]")
    #axes[2].grid(True)
    #axes[2].legend()

    #plt.tight_layout()
    #plt.show()

    # --------------------------------------------------
    # Calculate tracking performance
    # --------------------------------------------------

    mask = t_eval >= 1.0

    phi_error_baseline = (
        phi_commands - baseline.y[6, :]
    )

    phi_error_feedforward = (
        phi_commands - feedforward.y[6, :]
    )

    # NumPy version compatibility
    if hasattr(np, "trapezoid"):
        integrate = np.trapezoid
    else:
        integrate = np.trapz

    iae_baseline = integrate(
        np.abs(phi_error_baseline[mask]),
        t_eval[mask]
    )

    iae_feedforward = integrate(
        np.abs(phi_error_feedforward[mask]),
        t_eval[mask]
    )

    improvement = (
        (iae_baseline - iae_feedforward)
        / iae_baseline
    ) * 100.0

    print("\nBank-angle tracking performance")
    print("--------------------------------")
    print(
        f"Baseline IAE: "
        f"{np.rad2deg(iae_baseline):.4f} deg*s"
    )
    print(
        f"Feedforward IAE: "
        f"{np.rad2deg(iae_feedforward):.4f} deg*s"
    )
    print(
        f"IAE improvement: {improvement:.2f}%"
    )

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()


    

    





