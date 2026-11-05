import numpy as np
import matplotlib.pyplot as plt

from src.aircraft import AircraftParameters
from src.trim import solve_full_trim, full_trim_state
from src.linearization import aircraft_state_jacobian
from src.stability import calculate_eigenmodes, extract_state_subsystem
from src.integrator import integrate_aircraft_model
from src.state import AircraftState

def main():

    # -----------------------------------------
    # Aircraft and flight conditions
    # -----------------------------------------

    aircraft = AircraftParameters()

    Va = 25.0
    altitude = 500.0

    # -----------------------------------------
    # Calculate full trim
    # -----------------------------------------

    trim_result = solve_full_trim(
        Va = Va,
        altitude = altitude,
        aircraft = aircraft
    )

    if not trim_result.success:
        raise RuntimeError("Trim solver failed. ")
    
    alpha, phi, delta_e, delta_a, delta_r, delta_t = (
        trim_result.x
    )

    trim_state = full_trim_state(
        Va=Va,
        altitude=altitude,
        alpha=alpha,
        phi=phi
    )

    # -------------------------------------
    # Calculate state jacobian
    # -------------------------------------

    A = aircraft_state_jacobian(
        state = trim_state,
        delta_e = delta_e,
        delta_a = delta_a,
        delta_r = delta_r,
        delta_t = delta_t,
        aircraft = aircraft
    )

    lateral_indices = [4, 9, 11, 6]

    A_lateral = extract_state_subsystem(
        A,
        lateral_indices
    )

    eigenvalues, eigenvectors = calculate_eigenmodes(
        A_lateral
    )

    # -----------------------------------------
    # Identify spiral eigenmode
    # -----------------------------------------

    spiral_index = np.argmax(eigenvalues.real)

    spiral_eigenvalue = eigenvalues[spiral_index]

    if spiral_eigenvalue.real <= 0:
        raise RuntimeError(
            "No unstable spiral eigenvalue found."
        )
    
    if abs(spiral_eigenvalue.imag) > 1e-8:
        raise RuntimeError(
            "Selected eigenvalue is not real."
        )
    
    spiral_eigenvector = np.real(
        eigenvectors[:, spiral_index]
    )

    # -----------------------------------------
    # Scale spiral eigenvector 
    # -----------------------------------------

    initial_bank_disturbance = np.deg2rad(0.1)

    bank_component = spiral_eigenvector[3]

    if abs(bank_component) < 1e-10:
        raise RuntimeError(
            "Spiral eigenvector has negligible bank component."
        )
    
    scale_factor = (
        initial_bank_disturbance / bank_component
    )

    lateral_disturbance = (
        scale_factor * spiral_eigenvector
    )

    print("\nSpiral Mode")
    print("-------------")

    print(
        f"Eigenvalue: "
        f"{spiral_eigenvalue.real:+.6f} 1/s"
    )

    print("\nInitial Lateral Disturbance")

    print(
        f"  Lateral velocity: "
        f"{lateral_disturbance[0]:+.6f} m/s"
    )

    print(
        f"  Roll Rate: "
        f"{np.rad2deg(lateral_disturbance[1]):+.6f} deg/s"
    )

    print(
        f"  Yaw Rate: "
        f"{np.rad2deg(lateral_disturbance[2]):+.6f} deg/s"
    )

    print(
        f"  Bank Angle: "
        f"{np.rad2deg(lateral_disturbance[3]):+.6f} deg"
    )

    # -----------------------------------------
    # Construct disturbed initial state
    # -----------------------------------------

    disturbed_state_array = trim_state.to_array().copy()

    disturbed_state_array[lateral_indices] += (
        lateral_disturbance
    )

    disturbed_state = AircraftState.from_array(
        disturbed_state_array
    )

    # --------------------------------------
    # Simulation settings
    # --------------------------------------

    t_span = (0.0, 30.0)

    t_eval = np.linspace(
        t_span[0],
        t_span[1],
        601
    )

    # -------------------------------------
    # Baseline simulation
    # -------------------------------------

    baseline_solution = integrate_aircraft_model(
        initial_state = trim_state,
        delta_e = delta_e,
        delta_a = delta_a,
        delta_r = delta_r,
        delta_t = delta_t,
        aircraft = aircraft,
        t_span = t_span,
        t_eval = t_eval
    )

    # --------------------------------------
    # Disturbed simulation
    # --------------------------------------

    disturbed_solution = integrate_aircraft_model(
        initial_state = disturbed_state,
        delta_e = delta_e,
        delta_a = delta_a,
        delta_r = delta_r,
        delta_t = delta_t,
        aircraft = aircraft,
        t_span = t_span,
        t_eval = t_eval
    )

    if not baseline_solution.success:
        raise RuntimeError("Baseline simulation failed.")
    
    if not disturbed_solution.success:
        raise RuntimeError("Disturbed simulation failed.")
    
    # -----------------------------------------------
    # Calculate bank angle deviations
    # -----------------------------------------------

    bank_baseline = baseline_solution.y[6, :]

    bank_disturbed = disturbed_solution.y[6, :]

    bank_deviation = (
        bank_disturbed - bank_baseline
    )

    # ----------------------------------------------
    # Linear spiral-mode prediction
    # ----------------------------------------------

    bank_prediction = (
        initial_bank_disturbance
        * np.exp(spiral_eigenvalue.real * t_eval)
    )

    # ----------------------------------------------
    # Calculate prediction error
    # ----------------------------------------------

    prediction_error = (
        bank_deviation - bank_prediction
    )

    max_error_deg = np.max(
        np.abs(np.rad2deg(prediction_error))
    )

    final_relative_error = (
        abs(prediction_error[-1])
        / abs(bank_prediction[-1])
        * 100.0
    )

    print("\nNonlinear vs linear comparison")
    print("--------------------------------")

    print(
        f"Initial bank disturbance: "
        f"{np.rad2deg(initial_bank_disturbance):.4f} deg"
    )

    print(
        f"Predicted final deviation: "
        f"{np.rad2deg(bank_prediction[-1]):.4f} deg"
    )

    print(
        f"Nonlinear final deviation: "
        f"{np.rad2deg(bank_deviation[-1]):.4f} deg"
    )

    print(
        f"Maximum absolute prediction error: "
        f"{max_error_deg:.4f} deg"
    )

    print(
        f"Final relative prediction error: "
        f"{final_relative_error:.2f}%"
    )

    # ------------------------------------------
    # Plot bank-angle growth 
    # ------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        t_eval,
        np.rad2deg(bank_deviation),
        label = "Nonlinear simulation",
        linewidth = 2
    )

    ax.plot(
        t_eval,
        np.rad2deg(bank_prediction),
        "--",
        label = "Linear spiral prediction",
        linewidth = 2
    )

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Bank Angle Deviation [deg]")
    ax.set_title("Spiral Instability: Nonlinear vs Linear")

    ax.grid(True)
    ax.legend()

    plt.tight_layout()

    # ---------------------------------------------------
    # Plot Lateral/Directional State Deviations
    # ---------------------------------------------------

    fig, axes = plt.subplots(
        2, 2, 
        figsize=(11, 7),
        sharex=True
    )

    state_names = [
        "Lateral velocity",
        "Roll rate",
        "Yaw rate",
        "Bank angle"
    ]

    units = [
        "m/s",
        "deg/s",
        "deg/s",
        "deg"
    ]

    for i, state_index in enumerate(lateral_indices):

        row = i // 2
        col = i % 2

        deviation = (
            disturbed_solution.y[state_index, :]
            - baseline_solution.y[state_index, :]
        )

        if i > 0:
            deviation = np.rad2deg(deviation)

        axes[row, col].plot(
            t_eval, 
            deviation
        )

        axes[row, col].set_title(state_names[i])
        axes[row, col].set_ylabel(units[i])
        axes[row, col].grid(True)
    
    for ax in axes[-1, :]:
        ax.set_xlabel("Time [s]")

    fig.suptitle(
        "Nonlinear Spiral-mode State Deviations"
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
















