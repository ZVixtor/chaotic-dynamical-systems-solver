import numpy as np
def euler_step (func : callable, t : float, y : np.ndarray, dt : float, *args) -> np.ndarray:
    dydt = func(t, y, *args)
    return y + dydt * dt

def rk4_step (func : callable, t : float, y : np.ndarray, dt : float, *args) -> np.ndarray:
    k1 = func(t, y, *args)
    k2 = func(t + 0.5 * dt, y + 0.5 * dt * k1, *args)
    k3 = func(t + 0.5 * dt, y + 0.5 * dt * k2, *args)
    k4 = func(t + dt, y + dt * k3, *args)
    return y + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

def solve_ode (method : str, func : callable, y0 : np.ndarray, t_span : tuple[float, float], dt : float, *args) -> tuple[np.ndarray, np.ndarray]:
    t0, tend = t_span
    t_eval = np.arange(t0, tend, dt)
    n_steps = len(t_eval)

    y_history = np.zeros((4, n_steps))
    y_history[:, 0] = y0

    step_func = euler_step if method.lower() == 'euler' else rk4_step

    for i in range(n_steps - 1):
        t_curr = t_eval[i]
        y_curr = y_history[:, i]
        y_history[:, i + 1] = step_func(func, t_curr, y_curr, dt, *args)

    return t_eval, y_history