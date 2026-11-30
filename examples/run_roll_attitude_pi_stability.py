import numpy as np
import matplotlib.pyplot as plt

from src.aircraft import AircraftParameters

from src.trim import (
    solve_full_trim,
    full_trim_state
)

from src.linearization import (
    aircraft_state_jacobian,
    aircraft_control_jacobian,
    roll_attitude_pi_closed_loop_matrix
)

from src.stability import (
    extract_state_subsystem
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
    # 2. Linearized aircraft dynamics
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

    # --------------------------------------------------
    # 3. Controller gains
    # --------------------------------------------------

    desired_roll_pole = -25.0

    Kp = (
        A[9, 9] - desired_roll_pole
    ) / B[9, 1]

    Kff = -A[9, 9] / B[9, 1]

    K_phi = 1.0

    integral_gains = [
        0.0,
        0.025,
        0.05,
        0.1,
        0.2
    ]

    print("\nRoll-Attitude PI Stability Analysis")
    print("=" * 50)

    print(f"Kp: {Kp:.6f} s")
    print(f"Kff: {Kff:.6f} s")
    print(f"K_phi: {K_phi:.6f} 1/s")

    print(
        f"Trim bank angle: "
        f"{np.rad2deg(trim_state.phi):.6f} deg"
    )

    print(
        f"Trim pitch angle: "
        f"{np.rad2deg(trim_state.theta):.6f} deg"
    )

    # --------------------------------------------------
    # 4. State subsystem definitions
    # --------------------------------------------------

    lateral_indices = [
        4, 9, 11, 6
    ]

    lateral_aug_indices = [
        4, 9, 11, 6, 12
    ]

    eigenvalue_tolerance = 1e-6

    results = {}

    # --------------------------------------------------
    # 5. Open-loop lateral stability
    # --------------------------------------------------

    A_lat_open = extract_state_subsystem(
        A,
        lateral_indices
    )

    eigenvalues_open = np.linalg.eigvals(
        A_lat_open
    )

    print("\nOpen-Loop Lateral Eigenvalues")
    print("-" * 50)

    for eigenvalue in sorted(
        eigenvalues_open,
        key=lambda value: value.real
    ):

        print(
            f"{eigenvalue.real:+.6f}"
            f"{eigenvalue.imag:+.6f}j"
        )

    # --------------------------------------------------
    # 6. Evaluate each integral gain
    # --------------------------------------------------

    for Ki in integral_gains:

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

        # When Ki = 0, remove the inactive integral
        # state to match the actual P-only controller.
        if Ki == 0.0:

            A_full_cl = A_aug[:12, :12]

            A_lat_cl = extract_state_subsystem(
                A_full_cl,
                lateral_indices
            )

        else:

            A_full_cl = A_aug

            A_lat_cl = extract_state_subsystem(
                A_aug,
                lateral_aug_indices
            )

        # Calculate eigenvalues
        eigenvalues_full = np.linalg.eigvals(
            A_full_cl
        )

        eigenvalues_lat = np.linalg.eigvals(
            A_lat_cl
        )

        # Classify full-system eigenvalues
        stable_full = eigenvalues_full[
            eigenvalues_full.real
            < -eigenvalue_tolerance
        ]

        unstable_full = eigenvalues_full[
            eigenvalues_full.real
            > eigenvalue_tolerance
        ]

        neutral_full = eigenvalues_full[
            np.abs(eigenvalues_full.real)
            <= eigenvalue_tolerance
        ]

        # Dominant lateral eigenvalue
        dominant_lat = eigenvalues_lat[
            np.argmax(eigenvalues_lat.real)
        ]

        lateral_stable = np.all(
            eigenvalues_lat.real
            < -eigenvalue_tolerance
        )

        # Estimate dominant lateral time constant
        if dominant_lat.real < -eigenvalue_tolerance:

            dominant_time_constant = (
                -1.0 / dominant_lat.real
            )

        else:

            dominant_time_constant = np.nan

        results[Ki] = {
            "A_full": A_full_cl,
            "A_lat": A_lat_cl,
            "eigenvalues_full": eigenvalues_full,
            "eigenvalues_lat": eigenvalues_lat,
            "stable_full": stable_full,
            "unstable_full": unstable_full,
            "neutral_full": neutral_full,
            "dominant_lat": dominant_lat,
            "dominant_time_constant":
                dominant_time_constant,
            "lateral_stable": lateral_stable
        }

        # --------------------------------------------------
        # Print detailed eigenvalue results
        # --------------------------------------------------

        print(f"\nKi = {Ki:.3f} 1/s^2")
        print("-" * 50)

        print("Lateral Eigenvalues:")

        for eigenvalue in sorted(
            eigenvalues_lat,
            key=lambda value: value.real
        ):

            print(
                f"  {eigenvalue.real:+.6f}"
                f"{eigenvalue.imag:+.6f}j"
            )

        print("\nFull-System Eigenvalues:")

        for eigenvalue in sorted(
            eigenvalues_full,
            key=lambda value: value.real
        ):

            print(
                f"  {eigenvalue.real:+.6f}"
                f"{eigenvalue.imag:+.6f}j"
            )

        print(
            f"\nLateral subsystem stable: "
            f"{lateral_stable}"
        )

        print(
            f"Full-system stable eigenvalues: "
            f"{len(stable_full)}"
        )

        print(
            f"Full-system unstable eigenvalues: "
            f"{len(unstable_full)}"
        )

        print(
            f"Full-system neutral eigenvalues: "
            f"{len(neutral_full)}"
        )

        print(
            f"Dominant lateral eigenvalue: "
            f"{dominant_lat.real:+.6f}"
            f"{dominant_lat.imag:+.6f}j"
        )

        print(
            f"Dominant lateral time constant: "
            f"{dominant_time_constant:.4f} s"
        )

    # --------------------------------------------------
    # 7. Summary table
    # --------------------------------------------------

    print("\nClosed-Loop Stability Summary")
    print("=" * 82)

    print(
        f"{'Ki':>8}"
        f"{'Max Re(lat)':>16}"
        f"{'Tau [s]':>12}"
        f"{'Lat stable':>14}"
        f"{'Unstable':>12}"
        f"{'Neutral':>12}"
    )

    print("-" * 82)

    for Ki, result in results.items():

        print(
            f"{Ki:>8.3f}"
            f"{result['dominant_lat'].real:>16.6f}"
            f"{result['dominant_time_constant']:>12.4f}"
            f"{str(result['lateral_stable']):>14}"
            f"{len(result['unstable_full']):>12}"
            f"{len(result['neutral_full']):>12}"
        )

    # --------------------------------------------------
    # 8. Plot lateral eigenvalues
    # --------------------------------------------------

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6)
    )

    colors = plt.cm.viridis(
        np.linspace(
            0.1, 0.9,
            len(integral_gains)
        )
    )

    for ax in axes:

        ax.scatter(
            eigenvalues_open.real,
            eigenvalues_open.imag,
            marker="x",
            color="black",
            s=90,
            label="Open loop"
        )

        for Ki, color in zip(
            integral_gains,
            colors
        ):

            eigenvalues = results[Ki][
                "eigenvalues_lat"
            ]

            label = (
                "P + compensation"
                if Ki == 0.0
                else f"Ki = {Ki:.3f}"
            )

            ax.scatter(
                eigenvalues.real,
                eigenvalues.imag,
                marker="o",
                facecolors="none",
                edgecolors=color,
                s=85,
                linewidths=1.5,
                label=label
            )

        ax.axvline(
            0.0,
            color="red",
            linestyle="--",
            alpha=0.6
        )

        ax.axhline(
            0.0,
            color="gray",
            linewidth=0.8
        )

        ax.set_xlabel("Real part [1/s]")
        ax.set_ylabel("Imaginary part [rad/s]")

        ax.grid(True)

    axes[0].set_title(
        "Lateral Closed-Loop Eigenvalues"
    )

    axes[0].legend()

    axes[1].set_title(
        "Slow Lateral Modes — Zoomed"
    )

    axes[1].set_xlim(-2.0, 0.25)
    axes[1].set_ylim(-1.0, 1.0)

    plt.tight_layout()

    # --------------------------------------------------
    # 9. Dominant mode sensitivity
    # --------------------------------------------------

    dominant_real_parts = [
        results[Ki]["dominant_lat"].real
        for Ki in integral_gains
    ]

    time_constants = [
        results[Ki]["dominant_time_constant"]
        for Ki in integral_gains
    ]

    fig2, axes2 = plt.subplots(
        2, 1,
        figsize=(9, 8),
        sharex=True
    )

    axes2[0].plot(
        integral_gains,
        dominant_real_parts,
        "o-"
    )

    axes2[0].axhline(
        0.0,
        color="red",
        linestyle="--"
    )

    axes2[0].set_ylabel(
        "Dominant real part [1/s]"
    )

    axes2[0].set_title(
        "Dominant Lateral Mode Sensitivity"
    )

    axes2[0].grid(True)

    axes2[1].plot(
        integral_gains,
        time_constants,
        "o-"
    )

    axes2[1].set_ylabel(
        "Dominant time constant [s]"
    )

    axes2[1].set_xlabel(
        "Integral gain Ki [1/s²]"
    )

    axes2[1].grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
