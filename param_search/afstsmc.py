import numpy as np
from scipy.optimize import differential_evolution
from numba import jit

m1 = 1.0  # kg
m2 = 1.5  # kg
a_m = m1 + m2
l1 = 1.0  # m
l2 = 1.0  # m
g = 9.8  # m/s^2
membership_grade_parameters = np.array(
    [-np.pi / 6, -np.pi / 12, 0, np.pi / 12, np.pi / 6]
)
sim_time = 10.0
timestep = 2e-4

error_weight = 10
torque_weight = 1 / 100000
torque_change_weight = 1 / 10000


@jit(nopython=True, fastmath=True)
def get_inertia_matrix(q2):
    cosq2 = np.cos(q2)
    return np.array(
        [
            [
                a_m * l1**2 + m2 * l2**2 + 2 * m2 * l1 * l2 * cosq2,
                m2 * l2**2 + m2 * l1 * l2 * cosq2,
            ],
            [
                m2 * l2**2 + m2 * l1 * l2 * cosq2,
                m2 * l2**2,
            ],
        ]
    )


@jit(nopython=True, fastmath=True)
def get_coriolis_matrix(q2, q1_dot, q2_dot):
    sinq2 = np.sin(q2)
    return np.array(
        [
            [
                -m2 * l1 * l2 * sinq2 * q2_dot,
                -m2 * l1 * l2 * sinq2 * (q1_dot + q2_dot),
            ],
            [
                m2 * l1 * l2 * sinq2 * q1_dot,
                0.0,
            ],
        ]
    )


@jit(nopython=True, fastmath=True)
def get_gravity_vector(q1, q2):
    return np.array(
        [
            a_m * l1 * g * np.cos(q1) + m2 * l2 * g * np.cos(q1 + q2),
            m2 * l2 * g * np.cos(q1 + q2),
        ]
    )


@jit(nopython=True, fastmath=True)
def get_fuzzy_vectors(q1_dot, q2_dot):
    fuzzy_vector1 = np.zeros(5)
    fuzzy_vector2 = np.zeros(5)
    for i in range(5):
        fuzzy_vector1[i] = np.exp(
            -(((q1_dot - membership_grade_parameters[i]) / (np.pi / 24)) ** 2)
        )
        fuzzy_vector2[i] = np.exp(
            -(((q2_dot - membership_grade_parameters[i]) / (np.pi / 24)) ** 2)
        )

    fuzzy_vector1_sum = np.sum(fuzzy_vector1)
    fuzzy_vector1 = (
        fuzzy_vector1[:] / 5.0
        if fuzzy_vector1_sum < 1e-9
        else fuzzy_vector1 / fuzzy_vector1_sum
    )

    fuzzy_vector2_sum = np.sum(fuzzy_vector2)
    fuzzy_vector2 = (
        np.ones(5) / 5.0
        if fuzzy_vector2_sum < 1e-9
        else fuzzy_vector2 / fuzzy_vector2_sum
    )
    return fuzzy_vector1, fuzzy_vector2


@jit(nopython=True, fastmath=True)
def get_afstsmc_control_torque(
    inertia_matrix,
    q_r_dot_dot,
    coriolis_matrix,
    q_r_dot,
    gravity_vector,
    estimated_uncertainty,
    sliding_surface,
    sliding_surface_integral1,
    sliding_surface_integral2,
    k1,
    k2,
):
    return (
        inertia_matrix @ q_r_dot_dot
        + coriolis_matrix @ q_r_dot
        + gravity_vector
        + estimated_uncertainty
        - k1 * np.sqrt(np.abs(sliding_surface)) * np.sign(sliding_surface)
        - k2 * np.array([sliding_surface_integral1, sliding_surface_integral2])
    )


@jit(nopython=True, fastmath=True)
def time_derivative(t, state, parameters, last_tau1, last_tau2):
    if not np.all(np.isfinite(state[:4])) or np.max(np.abs(state[:4])) > 1e4:
        return None, last_tau1, last_tau2

    k1, k2, c, adaptive_constant_exponent = parameters
    adaptive_constant = 10**adaptive_constant_exponent

    q1, q1_dot, q2, q2_dot = state[0:4]
    adaptive_fuzzy_weights1 = state[4:9]
    adaptive_fuzzy_weights2 = state[9:14]
    sliding_surface_integral1 = state[14]
    sliding_surface_integral2 = state[15]

    q = np.array([q1, q2])
    q_dot = np.array([q1_dot, q2_dot])
    q_d = np.array([0.5 * np.sin(t), 0.3 * np.sin(t)])
    q_d_dot = np.array([0.5 * np.cos(t), 0.3 * np.cos(t)])
    q_d_dot_dot = np.array([-0.5 * np.sin(t), -0.3 * np.sin(t)])

    e = q - q_d
    e_dot = q_dot - q_d_dot
    q_r_dot = q_d_dot - c * e
    q_r_dot_dot = q_d_dot_dot - c * e_dot
    sliding_surface = c * e + e_dot

    inertia_matrix = get_inertia_matrix(q2)
    coriolis_matrix = get_coriolis_matrix(q2, q1_dot, q2_dot)
    gravity_vector = get_gravity_vector(q1, q2)
    fuzzy_vector1, fuzzy_vector2 = get_fuzzy_vectors(q1_dot, q2_dot)
    estimated_uncertainty = np.array(
        [
            np.dot(adaptive_fuzzy_weights1, fuzzy_vector1),
            np.dot(adaptive_fuzzy_weights2, fuzzy_vector2),
        ]
    )

    control_torque = get_afstsmc_control_torque(
        inertia_matrix,
        q_r_dot_dot,
        coriolis_matrix,
        q_r_dot,
        gravity_vector,
        estimated_uncertainty,
        sliding_surface,
        sliding_surface_integral1,
        sliding_surface_integral2,
        k1,
        k2,
    )

    friction_vector = np.array(
        [
            15 * q1_dot + 6 * np.sign(q1_dot),
            15 * q2_dot + 6 * np.sign(q2_dot),
        ]
    )
    disturbances_vector = np.array([0.2 * np.sin(t), 0.3 * np.cos(t)])
    net_torque = (
        control_torque
        - coriolis_matrix @ q_dot
        - gravity_vector
        - friction_vector
        - disturbances_vector
    )
    angular_acceleration = np.linalg.solve(inertia_matrix, net_torque)

    fuzzy_weight_update1 = -(adaptive_constant**-1) * sliding_surface[0] * fuzzy_vector1
    fuzzy_weight_update2 = -(adaptive_constant**-1) * sliding_surface[1] * fuzzy_vector2

    cost_change = (
        error_weight * (e[0] ** 2 + e[1] ** 2)
        + torque_weight * (control_torque[0] ** 2 + control_torque[1] ** 2)
        + torque_change_weight
        * ((control_torque[0] - last_tau1) ** 2 + (control_torque[1] - last_tau2) ** 2)
    )

    return (
        np.array(
            [
                q1_dot,
                angular_acceleration[0],
                q2_dot,
                angular_acceleration[1],
                *fuzzy_weight_update1,
                *fuzzy_weight_update2,
                np.sign(sliding_surface[0]),
                np.sign(sliding_surface[1]),
                cost_change,
            ]
        ),
        control_torque[0],
        control_torque[1],
    )


@jit(nopython=True, fastmath=True)
def simulation(parameters):
    x = np.zeros(17)
    last_tau1 = 0.0
    last_tau2 = 0.0
    for i in range(int(round(sim_time / timestep))):
        t = i * timestep
        k1, last_tau1, last_tau2 = time_derivative(
            t, x, parameters, last_tau1, last_tau2
        )
        if k1 is None:
            return 10000.0
        k2, _, _ = time_derivative(
            t + timestep / 2, x + timestep / 2 * k1, parameters, last_tau1, last_tau2
        )
        if k2 is None:
            return 10000.0
        k3, _, _ = time_derivative(
            t + timestep / 2, x + timestep / 2 * k2, parameters, last_tau1, last_tau2
        )
        if k3 is None:
            return 10000.0
        k4, _, _ = time_derivative(
            t + timestep, x + timestep * k3, parameters, last_tau1, last_tau2
        )
        if k4 is None:
            return 10000.0
        x = x + timestep * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return x[16]


def afstsmc_parameter_search():
    bounds = [(0.01, 50), (0.01, 50), (1, 50), (-6, 0)]
    result = differential_evolution(
        simulation,
        bounds,
        popsize=30,
        maxiter=150,
        mutation=(0.5, 1.0),
        recombination=0.7,
        tol=1e-4,
        atol=1e-4,
        workers=-1,
        updating="deferred",
        disp=True,
    )
    print(f"Optimal parameters (k1, k2, c, adaptive_constant_exponent): {result.x}")
    print(f"Optimal cost: {result.fun}")


if __name__ == "__main__":
    afstsmc_parameter_search()
