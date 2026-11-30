import sys
from pathlib import Path
import numpy as np
import pytest


root_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(root_dir))

from src.integrators import solve_ode
from src.physics import compute_energy, double_pendulum_derivatives


def test_small_angle_harmonic_period():
    L1 = 1.0
    L2 = 1.0
    m1 = 1.0
    m2 = 0.0001
    g = 9.81

    T_theoretical = 2.0 * np.pi * np.sqrt(L1 / g)

    y0 = np.array([0.05, 0.0, 0.0, 0.0])
    dt = 0.001
    t_span = (0.0, 3.0 * T_theoretical)

    t_eval, y_history = solve_ode("rk4", double_pendulum_derivatives, y0, t_span, dt, m1, m2, L1, L2, g,)

    omega1 = y_history[2, :]

    peak_indices = np.where((omega1[:-1] > 0) & (omega1[1:] <= 0))[0]

    assert len(peak_indices) >= 2

    T_numerical = t_eval[peak_indices[1]] - t_eval[peak_indices[0]]

    assert pytest.approx(T_theoretical, rel=1e-2) == T_numerical


def test_rk4_energy_conservation():
    m1, m2 = 1.0, 1.0
    L1, L2 = 1.0, 1.0
    g = 9.81

    y0 = np.array([np.pi / 4, np.pi / 4, 0.0, 0.0])
    dt = 0.01
    t_span = (0.0, 5.0)

    t_eval, y_history = solve_ode("rk4", double_pendulum_derivatives, y0, t_span, dt, m1, m2, L1, L2, g,)

    _, _, E_history = compute_energy(y_history, m1, m2, L1, L2, g)
    E0 = E_history[0]

    # Error relativo de energía
    energy_drift = np.abs((E_history - E0) / E0)

    # El drift máximo en RK4 debe ser inferior a 1e-3
    assert np.max(energy_drift) < 1e-3