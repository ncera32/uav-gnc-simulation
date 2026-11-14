import numpy as np
import matplotlib.pyplot as plt

from src.aircraft import AircraftParameters
from src.state import AircraftState
from src.trim import solve_full_trim, full_trim_state
from src.linearization import aircraft_state_jacobian, aircraft_control_jacobian
from src.integrator import integrate_aircraft_model, integrate_aircraft_closed_loop
from src.controllers import roll_rate_controller

def main():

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

    # roll-rate state index: 9
    # aileron control index: 1

    a_p = A[9, 9]
    b_p = B[9, 1]

    desired_pole = -25.0

    Kp = (a_p - desired_pole) / b_p

    if Kp <= 0:
        raise RuntimeError(
            "Calculated roll-rate gain is not positive."
        )
    
    print("\nRoll-Rate Controller Design")
    print("-----------------------------")
    print(f"a_p: {a_p:.6f} 1/s")
    print(f"b_p: {b_p:.6f} 1/s^2")
    print(f"Desired Pole: {desired_pole:.3f} 1/s")
    print(f"Kp: {Kp:.6f} s")

    # -------------------------------------------------
    # Define Roll-Rate Feedback Controller
    # -------------------------------------------------

    p_command = 0.0

    def control_law(t, state):

        delta_a_command = roll_rate_controller(
            p_command = p_command,
            p_measured = state.p,
            delta_a_trim = delta_a,
            Kp = Kp
        )

        return (
            delta_e,
            delta_a_command,
            delta_r,
            delta_t
        )
    
    # -----------------------------------------------
    # Construct disturbed initial state
    # -----------------------------------------------

    initial_roll_rate = np.deg2rad(5.0)

    disturbed_array = trim_state.to_array().copy()

    disturbed_array[9] += initial_roll_rate

    disturbed_state = AircraftState.from_array(
        disturbed_array
    )

    # -----------------------------------------------
    # Simulation Settings
    # -----------------------------------------------

    t_span = (0.0, 5.0)

    t_eval = np.linspace(
        t_span[0],
        t_span[1],
        501
    )

    # ----------------------------------------------
    # Open-loop simulation
    # ----------------------------------------------

    open_loop = integrate_aircraft_model(
        initial_state = disturbed_state,
        delta_e = delta_e,
        delta_a = delta_a,
        delta_r = delta_r,
        delta_t = delta_t,
        aircraft = aircraft,
        t_span = t_span,
        t_eval = t_eval
    )

    # ----------------------------------------------
    # CLosed-loop simulation
    # ----------------------------------------------

    closed_loop = integrate_aircraft_closed_loop(
        initial_state = disturbed_state,
        control_law = control_law,
        aircraft = aircraft,
        t_span = t_span,
        t_eval = t_eval
    )

    if not open_loop.success:
        raise RuntimeError("Open-lopp integration failed.")
    
    if not closed_loop.success:
        raise RuntimeError("Closed-lopp integration failed.")
    
    # ----------------------------------------------
    # Reconstruct Control Commands
    # ----------------------------------------------

    aileron_commands = []

    for t, state_array in zip(
        closed_loop.t,
        closed_loop.y.T
    ):
        
        state = AircraftState.from_array(state_array)

        _, delta_a_command, _, _ = control_law(
            t,
            state
        )

        aileron_commands.append(delta_a_command)

    aileron_commands = np.asarray(
        aileron_commands
    )

    # This approach is appropriate for your current proportional controller because it has no internal state.
    # Later, when we introduce integral control, discrete-time updates, or actuator dynamics, we'll need a more deliberate method for recording control histories


    # ------------------------------------------
    # Performance metrics
    # ------------------------------------------

    p_open = np.rad2deg(open_loop.y[9, :])
    p_closed = np.rad2deg(closed_loop.y[9, :])

    # Peak reverse roll rate
    min_open = np.min(p_open)
    min_closed = np.min(p_closed)

    # Integrated absolute roll-rate error
    iae_open = np.trapezoid(
        np.abs(p_open),
        open_loop.t
    )

    iae_closed = np.trapezoid(
        np.abs(p_closed),
        closed_loop.t
    )

    improvement = (
        (iae_open - iae_closed) / iae_open
    ) * 100.0

    print("\nRoll-rate response metrics")
    print("--------------------------")
    print(f"Open-loop minimum: {min_open:.4f} deg/s")
    print(f"Closed-loop minimum: {min_closed:.4f} deg/s")
    print(f"Open-loop IAE: {iae_open:.6f} deg")
    print(f"Closed-loop IAE: {iae_closed:.6f} deg")
    print(f"IAE improvement: {improvement:.2f}%")

    # -------------------------------------------
    # Plot roll-rate response
    # -------------------------------------------

    fig, axes = plt.subplots(
        2, 1,
        figsize=(9, 8),
        sharex=True
    )

    axes[0].plot(
        open_loop.t,
        np.rad2deg(open_loop.y[9, :]),
        label="Open-loop",
        linewidth=2
    )

    axes[0].plot(
        closed_loop.t,
        np.rad2deg(closed_loop.y[9, :]),
        label="Closed-loop",
        linewidth=2
    )

    axes[0].axhline(
        0.0,
        color="gray",
        linestyle="--",
        label="Roll-rate command"
    )

    axes[0].set_ylabel("Roll rate [deg/s]")
    axes[0].set_title("Roll-rate Disturbance Rejection")

    axes[0].grid(True)
    axes[0].legend()

    # -------------------------------------
    # Plot aileron commands
    # -------------------------------------

    axes[1].plot(
        closed_loop.t,
        np.rad2deg(aileron_commands),
        label="Closed-loop aileron",
        linewidth=2
    )

    axes[1].axhline(
        np.rad2deg(delta_a),
        color="gray",
        linestyle="--",
        label="Trim aileron"
    )

    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Aileron deflection [deg]")

    axes[1].grid(True)
    axes[1].legend()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
















