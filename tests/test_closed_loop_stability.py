import numpy as np

from src.linearization import roll_attitude_closed_loop_matrix

def test_roll_attitude_closed_loop_matrix():

    A = np.eye(12)
    B = np.zeros((12, 4))

    # Simple artificial aileron effectiveness
    B[9, 1] = 2.0

    Kp = 0.1
    K_phi = 1.0
    Kff = 0.2

    A_cl = roll_attitude_closed_loop_matrix(
        A=A,
        B=B,
        Kp=Kp,
        K_phi=K_phi,
        Kff=Kff
    )

    expected = A.copy()

    expected[9, 6] -= 2.0 * (Kp + Kff) * K_phi
    expected[9, 9] -= 2.0 * Kp

    np.testing.assert_allclose(
        A_cl,
        expected,
        rtol=1e-12,
        atol=1e-12
    )

def test_feedforward_changes_bank_angle_feedback():

    A = np.zeros((12, 12))
    B = np.zeros((12, 4))

    B[9, 1] = 1.0

    Kp = 0.03
    K_phi = 1.0
    Kff = 0.18

    A_p = roll_attitude_closed_loop_matrix(
        A, B, Kp, K_phi, Kff=0.0
    )

    A_ff = roll_attitude_closed_loop_matrix(
        A, B, Kp, K_phi, Kff=Kff
    )

    assert np.isclose(
        A_ff[9, 9],
        A_p[9, 9]
    )

    assert A_ff[9, 6] < A_p[9, 6]


