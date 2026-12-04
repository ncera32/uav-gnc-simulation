import numpy as np

from src.aircraft import AircraftParameters
from src.trim import solve_full_trim, full_trim_state
from src.linearization import (
    aircraft_state_jacobian,
    aircraft_control_jacobian,
    roll_attitude_closed_loop_matrix
)
from src.stability import calculate_eigenvalues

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

    A_cl_p = roll_attitude_closed_loop_matrix(
        A, B, Kp, K_phi, Kff=0.0
    )

    A_cl_ff = roll_attitude_closed_loop_matrix(
        A, B, Kp, K_phi, Kff=Kff
    )

    lateral_indices = [4, 9, 11, 6]

    A_lat = A[np.ix_(
        lateral_indices,
        lateral_indices
    )]

    A_lat_p = A_cl_p[np.ix_(
        lateral_indices,
        lateral_indices
    )]

    A_lat_ff = A_cl_ff[np.ix_(
        lateral_indices,
        lateral_indices
    )]

    eig_open = calculate_eigenvalues(A_lat)
    eig_p = calculate_eigenvalues(A_lat_p)
    eig_ff = calculate_eigenvalues(A_lat_ff)

    def print_eigenvalues(label, eigenvalues):

        print(f"\n{label}")
        print("-" * len(label))

        eigenvalues = sorted(
            eigenvalues,
            key=lambda value: value.real
        )

        for value in eigenvalues:
            print(
                f"{value.real:+.6f} "
                f"{value.imag:+.6f}j"
            )

    def summarize_stability(label, eigenvalues):

        max_real = np.max(eigenvalues.real)

        print(f"\n{label}")
        print(f"Largest real eigenvalue: {max_real:+.6f}")

        if max_real < 0.0:
            print("All lateral modes are asymptotically stable.")
        else:
            print("At least one lateral mode is not asymptotically stable.")
    
    summarize_stability("Open-loop", eig_open)
    summarize_stability("P only", eig_p)
    summarize_stability("P + feedforward", eig_ff)

    print("\nController gains")
    print("----------------")
    print(f"Kp: {Kp:.6f} s")
    print(f"K_phi: {K_phi:.6f} 1/s")
    print(f"Kff: {Kff:.6f} s")

    print_eigenvalues(
        "Open-loop lateral eigenvalues",
        eig_open
    )

    print_eigenvalues(
        "P-only closed-loop eigenvalues",
        eig_p
    )

    print_eigenvalues(
        "P + feedforward closed-loop eigenvalues",
        eig_ff
    )

if __name__ == "__main__":
    main()

    





