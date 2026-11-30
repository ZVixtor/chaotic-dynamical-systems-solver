import os
import matplotlib.pyplot as plt
import numpy as np

from src.integrators import solve_ode
from src.physics import compute_energy, double_pendulum_derivatives


def plot_simulation_results():
    """Ejecuta la simulación comparativa (Euler vs RK4), calcula la deriva energética

    y guarda las gráficas en la carpeta 'results/'.
    """
    # Parámetros físicos
    m1, m2 = 1.0, 1.0
    L1, L2 = 1.0, 1.0
    g = 9.81

    # Condición inicial caótica (ángulos grandes)
    y0 = np.array([np.pi / 2, np.pi / 2, 0.0, 0.0])
    dt = 0.005
    t_span = (0.0, 15.0)

    # Integración con Euler y RK4
    t_euler, y_euler = solve_ode(
        "euler",
        double_pendulum_derivatives,
        y0,
        t_span,
        dt,
        m1,
        m2,
        L1,
        L2,
        g,
    )
    t_rk4, y_rk4 = solve_ode(
        "rk4",
        double_pendulum_derivatives,
        y0,
        t_span,
        dt,
        m1,
        m2,
        L1,
        L2,
        g,
    )

    # Cálculo de energías
    _, _, E_euler = compute_energy(y_euler, m1, m2, L1, L2, g)
    _, _, E_rk4 = compute_energy(y_rk4, m1, m2, L1, L2, g)

    # Drift energético relativo: |E(t) - E0| / |E0|
    drift_euler = np.abs((E_euler - E_euler[0]) / E_euler[0])
    drift_rk4 = np.abs((E_rk4 - E_rk4[0]) / E_rk4[0])

    # Crear la figura comparativa
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Gráfica 1: Trayectoria Angular theta1(t)
    ax1.plot(t_euler, y_euler[0, :], label="Euler (1st-order)", alpha=0.7)
    ax1.plot(t_rk4, y_rk4[0, :], label="RK4 (4th-order)", color="green")
    ax1.set_title(r"Double Pendulum Motion: $\theta_1(t)$")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel(r"Angle $\theta_1$ (rad)")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    # Gráfica 2: Error / Drift de Energía (Escala Logarítmica)
    ax2.semilogy(
        t_euler,
        drift_euler,
        label="Euler Energy Drift",
        color="red",
        alpha=0.7,
    )
    ax2.semilogy(
        t_rk4, drift_rk4, label="RK4 Energy Drift", color="blue", linewidth=1.5
    )
    ax2.set_title(r"Energy Conservation Drift $\Delta E(t)$")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel(r"Relative Drift $\vert E(t) - E_0 \vert / E_0$")
    ax2.grid(True, which="both", linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()

    # Asegurar que la carpeta 'results/' existe y guardar la imagen
    os.makedirs("results", exist_ok=True)
    output_path = os.path.join("results", "energy_drift.png")
    plt.savefig(output_path, dpi=300)
    print(f"✅ Gráfica generada exitosamente en: {output_path}")


if __name__ == "__main__":
    plot_simulation_results()