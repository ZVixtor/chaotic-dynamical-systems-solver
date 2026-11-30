import numpy as np

def double_pendulum_derivatives(t: float, y: np.ndarray, m1: float, m2: float, L1: float, L2: float, g: float = 9.81) -> np.ndarray:
    theta1, theta2, omega1, omega2 = y
    delta_theta = theta1 - theta2

    N1 = -g * (2 * m1 + m2) * np.sin(theta1) - m2 * g * np.sin(theta1 - 2 * theta2) - 2 * np.sin(delta_theta) * m2 * (omega2**2 * L2 + omega1**2 * L1 * np.cos(delta_theta))
    D1 = L1 * (2 * m1 + m2 - m2 * np.cos(2 * theta1 - 2 * theta2))
    alpha1 = N1 / D1

    N2 = 2 * np.sin(delta_theta) * (omega1**2 * L1 * (m1 + m2) + g * (m1 + m2) * np.cos(theta1) + omega2**2 * L2 * m2 * np.cos(delta_theta))
    D2 = L2 * (2 * m1 + m2 - m2 * np.cos(2 * theta1 - 2 * theta2))
    alpha2 = N2 / D2

    return np.array([omega1, omega2, alpha1, alpha2])

def compute_energy(y: np.ndarray, m1: float, m2: float, L1: float, L2: float, g: float = 9.81) -> tuple:
    theta1, theta2, omega1, omega2 = y[0], y[1], y[2], y[3]
    delta_theta = theta1 - theta2

    T = 0.5 * m1 * (L1 * omega1)**2 + 0.5 * m2 * ((L1 * omega1)**2 + (L2 * omega2)**2 + 2 * L1 * L2 * omega1 * omega2 * np.cos(delta_theta))
    V = -(m1 + m2) * g * L1 * np.cos(theta1) - m2 * g * L2 * np.cos(theta2)
    E = T + V

    return T, V, E


