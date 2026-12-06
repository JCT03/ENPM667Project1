import numpy as np
import matplotlib.pyplot as plt
import os

m1 = 1  # kg
m2 = 1.5  # kg
a_m = m1 + m2
l1 = 1  # m
l2 = 1  # m
c = 7.84  # sliding surface constant
g = 9.8  # m/s^2
adaptive_constant = 10 ** (-3.47)
k1 = 37.09  # afstsmc first super-twisting constant
k2 = 1.17  # afstsmc second super-twisting constant
k3 = 8.47  # smc constant
k4 = 0.22  # afsmc constant
k5 = 28.93  # stsmc first super-twisting constant
k6 = 48.85  # stsmc second super-twisting constant
membership_grade_parameters = [-np.pi / 6, -np.pi / 12, 0, np.pi / 12, np.pi / 6]
sim_time = 10
timestep = 1e-5
save = 1e-3


def get_intertia_matrix(q1, q2):
    return np.array(
        [
            [
                a_m * l1**2 + m2 * l2**2 + 2 * m2 * l1 * l2 * np.cos(q2),
                m2 * l2**2 + m2 * l1 * l2 * np.cos(q2),
            ],
            [m2 * l2**2 + m2 * l1 * l2 * np.cos(q2), m2 * l2**2],
        ]
    )


def get_coriolis_matrix(q1, q2, q1_dot, q2_dot):
    return np.array(
        [
            [
                -m2 * l1 * l2 * np.sin(q2) * q2_dot,
                -m2 * l1 * l2 * np.sin(q2) * (q1_dot + q2_dot),
            ],
            [m2 * l1 * l2 * np.sin(q2) * q1_dot, 0],
        ]
    )


def get_gravity_vector(q1, q2):
    return np.array(
        [
            a_m * l1 * g * np.cos(q1) + m2 * l2 * g * np.cos(q1 + q2),
            m2 * l2 * g * np.cos(q1 + q2),
        ]
    )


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
    if fuzzy_vector1_sum < 1e-9:
        fuzzy_vector1 = np.ones(5) / 5
    else:
        fuzzy_vector1 = fuzzy_vector1 / fuzzy_vector1_sum

    fuzzy_vector2_sum = np.sum(fuzzy_vector2)
    if fuzzy_vector2_sum < 1e-9:
        fuzzy_vector2 = np.ones(5) / 5
    else:
        fuzzy_vector2 = fuzzy_vector2 / fuzzy_vector2_sum
    return fuzzy_vector1, fuzzy_vector2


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
):
    return (
        inertia_matrix @ q_r_dot_dot
        + coriolis_matrix @ q_r_dot
        + gravity_vector
        + estimated_uncertainty
        - k1 * np.sqrt(np.abs(sliding_surface)) * np.sign(sliding_surface)
        - k2 * np.array([sliding_surface_integral1, sliding_surface_integral2])
    )


def get_smc_control_torque(
    inertia_matrix,
    q_r_dot_dot,
    coriolis_matrix,
    q_r_dot,
    gravity_vector,
    estimated_uncertainty,
    sliding_surface,
    sliding_surface_integral1,
    sliding_surface_integral2,
):
    return (
        inertia_matrix @ q_r_dot_dot
        + coriolis_matrix @ q_r_dot
        + gravity_vector
        - k3 * np.sign(sliding_surface)
    )


def get_stsmc_control_torque(
    inertia_matrix,
    q_r_dot_dot,
    coriolis_matrix,
    q_r_dot,
    gravity_vector,
    estimated_uncertainty,
    sliding_surface,
    sliding_surface_integral1,
    sliding_surface_integral2,
):
    return (
        inertia_matrix @ q_r_dot_dot
        + coriolis_matrix @ q_r_dot
        + gravity_vector
        - k5 * np.sqrt(np.abs(sliding_surface)) * np.sign(sliding_surface)
        - k6 * np.array([sliding_surface_integral1, sliding_surface_integral2])
    )


def get_afsmc_control_torque(
    inertia_matrix,
    q_r_dot_dot,
    coriolis_matrix,
    q_r_dot,
    gravity_vector,
    estimated_uncertainty,
    sliding_surface,
    sliding_surface_integral1,
    sliding_surface_integral2,
):
    return (
        inertia_matrix @ q_r_dot_dot
        + coriolis_matrix @ q_r_dot
        + gravity_vector
        + estimated_uncertainty
        - k4 * np.sign(sliding_surface)
    )


def time_derivative(t, state, control_torque_function, extra_info=False):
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
    e = q - q_d  ## sign switched
    e_dot = q_dot - q_d_dot  ## sign switched
    q_r_dot = q_d_dot - c * e
    q_r_dot_dot = q_d_dot_dot - c * e_dot
    sliding_surface = c * e + e_dot

    inertia_matrix = get_intertia_matrix(q1, q2)
    coriolis_matrix = get_coriolis_matrix(q1, q2, q1_dot, q2_dot)
    gravity_vector = get_gravity_vector(q1, q2)
    fuzzy_vector1, fuzzy_vector2 = get_fuzzy_vectors(q1_dot, q2_dot)
    estimated_uncertainty = np.array(
        [
            np.dot(adaptive_fuzzy_weights1, fuzzy_vector1),
            np.dot(adaptive_fuzzy_weights2, fuzzy_vector2),
        ]
    )
    control_torque = control_torque_function(
        inertia_matrix,
        q_r_dot_dot,
        coriolis_matrix,
        q_r_dot,
        gravity_vector,
        estimated_uncertainty,
        sliding_surface,
        sliding_surface_integral1,
        sliding_surface_integral2,
    )

    friction_vector = np.array(
        [15 * q1_dot + 6 * np.sign(q1_dot), 15 * q2_dot + 6 * np.sign(q2_dot)]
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

    fuzzy_weight_update1 = (
        -(adaptive_constant ** (-1)) * sliding_surface[0] * fuzzy_vector1
    )
    fuzzy_weight_update2 = (
        -(adaptive_constant ** (-1)) * sliding_surface[1] * fuzzy_vector2
    )

    state = np.array(
        [
            q1_dot,
            angular_acceleration[0],  # q1_dot_dot
            q2_dot,
            angular_acceleration[1],  # q2_dot_dot
            *fuzzy_weight_update1,
            *fuzzy_weight_update2,
            np.sign(sliding_surface[0]),  # integral1 update
            np.sign(sliding_surface[1]),  # integral2 update
            np.abs(e[0]),  # IAE1
            np.abs(e[1]),  # IAE2
            t * np.abs(e[0]),  # ITAE1
            t * np.abs(e[1]),  # ITAE2
            np.abs(e[0]) ** 2,  # ISE1
            np.abs(e[1]) ** 2,  # ISE2
            t * np.abs(e[0]) ** 2,  # ITSE1
            t * np.abs(e[1]) ** 2,  # ITSE2
        ]
    )
    if not extra_info:
        return state
    info = np.array(
        [
            t,
            q_d[0],
            q_d[1],
            q1,
            q2,
            control_torque[0],
            control_torque[1],
            friction_vector[0] + disturbances_vector[0],
            friction_vector[1] + disturbances_vector[1],
            estimated_uncertainty[0],
            estimated_uncertainty[1],
        ]
    )
    return state, info


def simulation(control_torque_function):
    x = np.zeros(24)
    x[4:14] = 1
    info = []
    for i in range(int(sim_time / timestep)):
        t = i * timestep
        k1, save_values = time_derivative(t, x, control_torque_function, True)
        if i % (save / timestep) == 0:
            info.append(save_values)
        k2 = time_derivative(
            t + timestep / 2, x + timestep / 2 * k1, control_torque_function
        )
        k3 = time_derivative(
            t + timestep / 2, x + timestep / 2 * k2, control_torque_function
        )
        k4 = time_derivative(t + timestep, x + timestep * k3, control_torque_function)
        x = x + timestep * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    print("Joint 1 IAE: " + str(x[16]))
    print("Joint 2 IAE: " + str(x[17]))
    print("Joint 1 ITAE: " + str(x[18]))
    print("Joint 2 ITAE: " + str(x[19]))
    print("Joint 1 ISE: " + str(x[20]))
    print("Joint 2 ISE: " + str(x[21]))
    print("Joint 1 ITSE: " + str(x[22]))
    print("Joint 2 ITSE: " + str(x[23]))
    return np.array(info)


def plot_results(results, folder):
    os.makedirs(folder, exist_ok=True)

    plt.figure()
    plt.title("Position Tracking of Link 1")
    plt.xlabel("time (s)")
    plt.ylabel("q1 (rad)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        results[:, 0], results[:, 1], label="Desired Position", color="black", lw=3
    )
    plt.plot(
        results[:, 0],
        results[:, 3],
        label="Actual Position",
        linestyle="--",
        color="red",
        lw=3,
    )
    plt.legend()
    plt.savefig(folder + "/Link1Position.png")

    plt.figure()
    plt.title("Position Tracking of Link 2")
    plt.xlabel("time (s)")
    plt.ylabel("q2 (rad)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        results[:, 0], results[:, 2], label="Desired Position", color="black", lw=3
    )
    plt.plot(
        results[:, 0],
        results[:, 4],
        label="Actual Position",
        linestyle="--",
        color="red",
        lw=3,
    )
    plt.legend()
    plt.savefig(folder + "/Link2Position.png")

    plt.figure()
    plt.title("Position Tracking Error of Link 1")
    plt.xlabel("time (s)")
    plt.ylabel("error (rad)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        results[:, 0],
        results[:, 3] - results[:, 1],
        label="Error of Link 1",
        color="red",
        lw=3,
    )
    plt.legend()
    plt.savefig(folder + "/Link1PositionError.png")

    plt.figure()
    plt.title("Position Tracking Error of Link 2")
    plt.xlabel("time (s)")
    plt.ylabel("error (rad)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        results[:, 0],
        results[:, 4] - results[:, 2],
        label="Error of Link 2",
        color="red",
        lw=3,
    )
    plt.legend()
    plt.savefig(folder + "/Link2PositionError.png")

    plt.figure()
    plt.title("Control Input of Link 1")
    plt.xlabel("time (s)")
    plt.ylabel("Control Torque (Nm)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(results[:, 0], results[:, 5], color="red", lw=3)
    plt.savefig(folder + "/Link1Control.png")

    plt.figure()
    plt.title("Control Input of Link 2")
    plt.xlabel("time (s)")
    plt.ylabel("Control Torque (Nm)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(results[:, 0], results[:, 6], color="red", lw=3)
    plt.savefig(folder + "/Link2Control.png")

    plt.figure()
    plt.title("Uncertainty Estimate for Link 1")
    plt.xlabel("time (s)")
    plt.ylabel("torque (nm)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        results[:, 0],
        results[:, 7],
        label="Actual Unmodeled Dynamics",
        color="black",
        lw=3,
    )
    plt.plot(
        results[:, 0],
        results[:, 9],
        label="Uncertainty Estimation",
        linestyle="--",
        color="red",
        lw=3,
    )
    plt.legend()
    plt.savefig(folder + "/Link1Uncertainty.png")

    plt.figure()
    plt.title("Uncertainty Estimate for Link 2")
    plt.xlabel("time (s)")
    plt.ylabel("torque (nm)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        results[:, 0],
        results[:, 8],
        label="Actual Unmodeled Dynamics",
        color="black",
        lw=3,
    )
    plt.plot(
        results[:, 0],
        results[:, 10],
        label="Uncertainty Estimation",
        linestyle="--",
        color="red",
        lw=3,
    )
    plt.legend()
    plt.savefig(folder + "/Link2Uncertainty.png")


def plot_composite_results(afstsmc_results, smc_results, stsmc_results, afsmc_results):
    os.makedirs("composite", exist_ok=True)
    plt.figure()
    plt.title("Position Tracking of Link 1")
    plt.xlabel("time (s)")
    plt.ylabel("q1 (rad)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        afstsmc_results[:, 0],
        afstsmc_results[:, 1],
        label="Desired Position",
        color="black",
        lw=3,
    )
    plt.plot(
        afstsmc_results[:, 0],
        afstsmc_results[:, 3],
        label="AFST-SMC Position",
        linestyle="--",
        color="red",
        lw=2.75,
    )
    plt.plot(
        smc_results[:, 0],
        smc_results[:, 3],
        label="SMC Position",
        linestyle="--",
        color="orange",
        lw=2.5,
    )
    plt.plot(
        stsmc_results[:, 0],
        stsmc_results[:, 3],
        label="ST-SMC Position",
        linestyle="--",
        color="green",
        lw=2.25,
    )
    plt.plot(
        afsmc_results[:, 0],
        afsmc_results[:, 3],
        label="AF-SMC Position",
        linestyle="--",
        color="blue",
        lw=2,
    )
    plt.legend()
    plt.savefig("composite/Link1Position.png")

    plt.figure()
    plt.title("Position Tracking of Link 2")
    plt.xlabel("time (s)")
    plt.ylabel("q2 (rad)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        afstsmc_results[:, 0],
        afstsmc_results[:, 2],
        label="Desired Position",
        color="black",
        lw=3,
    )
    plt.plot(
        afstsmc_results[:, 0],
        afstsmc_results[:, 4],
        label="AFST-SMC Position",
        linestyle="--",
        color="red",
        lw=2.75,
    )
    plt.plot(
        smc_results[:, 0],
        smc_results[:, 4],
        label="SMC Position",
        linestyle="--",
        color="orange",
        lw=2.5,
    )
    plt.plot(
        stsmc_results[:, 0],
        stsmc_results[:, 4],
        label="ST-SMC Position",
        linestyle="--",
        color="green",
        lw=2.25,
    )
    plt.plot(
        afsmc_results[:, 0],
        afsmc_results[:, 4],
        label="AF-SMC Position",
        linestyle="--",
        color="blue",
        lw=2,
    )
    plt.legend()
    plt.savefig("composite/Link2Position.png")

    plt.figure()
    plt.title("Position Tracking Error of Link 1")
    plt.xlabel("time (s)")
    plt.ylabel("q1 (rad)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        afstsmc_results[:, 0],
        afstsmc_results[:, 3] - afstsmc_results[:, 1],
        label="AFST-SMC Error",
        linestyle="--",
        color="red",
        lw=2.75,
    )
    plt.plot(
        smc_results[:, 0],
        smc_results[:, 3] - smc_results[:, 1],
        label="SMC Error",
        linestyle="--",
        color="orange",
        lw=2.5,
    )
    plt.plot(
        stsmc_results[:, 0],
        stsmc_results[:, 3] - stsmc_results[:, 1],
        label="ST-SMC Error",
        linestyle="--",
        color="green",
        lw=2.25,
    )
    plt.plot(
        afsmc_results[:, 0],
        afsmc_results[:, 3] - afsmc_results[:, 1],
        label="AF-SMC Error",
        linestyle="--",
        color="blue",
        lw=2,
    )
    plt.legend()
    plt.savefig("composite/Link1PositionError.png")

    plt.figure()
    plt.title("Position Tracking Error of Link 2")
    plt.xlabel("time (s)")
    plt.ylabel("q2 (rad)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        afstsmc_results[:, 0],
        afstsmc_results[:, 4] - afstsmc_results[:, 2],
        label="AFST-SMC Error",
        linestyle="--",
        color="red",
        lw=2.75,
    )
    plt.plot(
        smc_results[:, 0],
        smc_results[:, 4] - smc_results[:, 2],
        label="SMC Error",
        linestyle="--",
        color="orange",
        lw=2.5,
    )
    plt.plot(
        stsmc_results[:, 0],
        stsmc_results[:, 4] - stsmc_results[:, 2],
        label="ST-SMC Error",
        linestyle="--",
        color="green",
        lw=2.25,
    )
    plt.plot(
        afsmc_results[:, 0],
        afsmc_results[:, 4] - afsmc_results[:, 2],
        label="AF-SMC Error",
        linestyle="--",
        color="blue",
        lw=2,
    )
    plt.legend()
    plt.savefig("composite/Link2PositionError.png")

    plt.figure()
    plt.title("Control Input of Link 1")
    plt.xlabel("time (s)")
    plt.ylabel("Control Torque (Nm)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        afstsmc_results[:, 0],
        afstsmc_results[:, 5],
        label="AFST-SMC Input",
        linestyle="--",
        color="red",
        lw=2.75,
    )
    plt.plot(
        smc_results[:, 0],
        smc_results[:, 5],
        label="SMC Input",
        linestyle="--",
        color="orange",
        lw=2.5,
    )
    plt.plot(
        stsmc_results[:, 0],
        stsmc_results[:, 5],
        label="ST-SMC Input",
        linestyle="--",
        color="green",
        lw=2.25,
    )
    plt.plot(
        afsmc_results[:, 0],
        afsmc_results[:, 5],
        label="AF-SMC Input",
        linestyle="--",
        color="blue",
        lw=2,
    )
    plt.legend()
    plt.savefig("composite/Link1Control.png")

    plt.figure()
    plt.title("Control Input of Link 2")
    plt.xlabel("time (s)")
    plt.ylabel("Control Torque (Nm)")
    plt.grid()
    plt.xlim(0, sim_time)
    plt.plot(
        afstsmc_results[:, 0],
        afstsmc_results[:, 6],
        label="AFST-SMC Input",
        linestyle="--",
        color="red",
        lw=2.75,
    )
    plt.plot(
        smc_results[:, 0],
        smc_results[:, 6],
        label="SMC Input",
        linestyle="--",
        color="orange",
        lw=2.5,
    )
    plt.plot(
        stsmc_results[:, 0],
        stsmc_results[:, 6],
        label="ST-SMC Input",
        linestyle="--",
        color="green",
        lw=2.25,
    )
    plt.plot(
        afsmc_results[:, 0],
        afsmc_results[:, 6],
        label="AF-SMC Input",
        linestyle="--",
        color="blue",
        lw=2,
    )
    plt.legend()
    plt.savefig("composite/Link2Control.png")


def all_results():
    global c
    global adaptive_constant
    print("==== afstsmc ====")
    afstsmc_results = simulation(get_afstsmc_control_torque)
    plot_results(afstsmc_results, "afstmc")

    c = 49.99
    print("==== smc ====")
    smc_results = simulation(get_smc_control_torque)
    plot_results(smc_results, "smc")

    c = 17.27
    print("==== stsmc ====")
    stsmc_results = simulation(get_stsmc_control_torque)
    plot_results(stsmc_results, "stsmc")

    c = 12.16
    adaptive_constant = 10 ** (-3.77)
    print("==== afsmc ====")
    afsmc_results = simulation(get_afsmc_control_torque)
    plot_results(afsmc_results, "afsmc")

    plot_composite_results(afstsmc_results, smc_results, stsmc_results, afsmc_results)


if __name__ == "__main__":
    all_results()
