import numpy as np
import pytest
import factorama


def test_position_kinematics_ballistic_recovery():
    graph = factorama.FactorGraph()
    times = [0.0, 0.25, 0.7, 1.3, 2.0]
    p0 = np.array([1.0, -2.0, 0.5])
    v0 = np.array([3.0, 1.5, 10.0])
    g = np.array([0.0, 0.0, -9.81])

    states = []
    for t in times:
        p_gt = p0 + v0 * t + 0.5 * g * t * t
        s = factorama.PositionKinematicState.create(
            graph, t, p_gt + np.array([0.8, -0.6, 0.4]), np.zeros(3), g
        )
        graph.emplace_factor(factorama.GenericPriorFactor, s.pos, p_gt, 0.05)
        states.append(s)

    sigmas = factorama.KinematicSigmas.from_accel_noise(0.05)
    for k in range(1, len(states)):
        factors = factorama.connect_kinematics(graph, states[k - 1], states[k], sigmas)
        assert len(factors) == 2

    graph.finalize_structure()
    optimizer = factorama.SparseOptimizer()
    settings = factorama.OptimizerSettings()
    settings.method = factorama.OptimizerMethod.GaussNewton
    optimizer.setup(graph, settings)
    optimizer.optimize()

    assert optimizer.current_stats.status == factorama.OptimizerStatus.SUCCESS
    for t, s in zip(times, states):
        p_gt = p0 + v0 * t + 0.5 * g * t * t
        v_gt = v0 + g * t
        assert np.linalg.norm(s.pos.pos_W() - p_gt) < 0.05
        assert np.linalg.norm(s.vel.value() - v_gt) < 0.05

    # Verify prediction helpers
    dt = 0.4
    t_end = times[-1]
    assert np.allclose(states[-1].predict_pos(dt), p0 + v0 * (t_end + dt) + 0.5 * g * (t_end + dt) ** 2, atol=0.1)
    assert np.allclose(states[-1].predict_vel(dt), v0 + g * (t_end + dt), atol=0.1)


def test_pose_kinematics_with_angular_velocity_and_linear_velocity_initial_index():
    graph = factorama.FactorGraph()
    times = [0.0, 0.5, 1.2, 2.0]
    p0 = np.array([0.0, 0.0, 0.0])
    v0 = np.array([2.0, -1.0, 0.5])
    omega_C = np.array([0.0, 0.1, 0.3])

    states = []
    for k, t in enumerate(times):
        p_gt = p0 + v0 * t
        R_gt = factorama.ExpMapSO3(-omega_C * t)
        s = factorama.PoseKinematicState.create(
            graph,
            t,
            p_gt + np.array([0.4, -0.3, 0.2]),
            factorama.ExpMapSO3(np.array([0.05, -0.05, 0.05])) @ R_gt,
            np.zeros(3),
            None,
            omega_C,
        )
        if k in (0, len(times) - 1):
            graph.emplace_factor(factorama.PosePositionPriorFactor, s.pose, p_gt, 0.01)
            graph.emplace_factor(factorama.PoseOrientationPriorFactor, s.pose, R_gt, 0.005)
        states.append(s)

    sigmas = factorama.KinematicSigmas.from_accel_noise(0.02, 0.01)
    for k in range(1, len(states)):
        factors = factorama.connect_kinematics(graph, states[k - 1], states[k], sigmas)
        assert len(factors) == 3

    graph.finalize_structure()
    optimizer = factorama.SparseOptimizer()
    settings = factorama.OptimizerSettings()
    settings.method = factorama.OptimizerMethod.LevenbergMarquardt
    optimizer.setup(graph, settings)
    optimizer.optimize()

    assert optimizer.current_stats.status == factorama.OptimizerStatus.SUCCESS
    for t, s in zip(times, states):
        p_gt = p0 + v0 * t
        R_gt = factorama.ExpMapSO3(-omega_C * t)
        assert np.linalg.norm(s.pose.pos_W() - p_gt) < 0.05
        assert np.linalg.norm(s.vel.value() - v0) < 0.05
        assert np.linalg.norm(factorama.LogMapSO3(s.pose.dcm_CW() @ R_gt.T)) < 0.02

    # Verify predict_dcm_CW
    dt = 0.5
    R_pred = states[-1].predict_dcm_CW(dt)
    R_expected = factorama.ExpMapSO3(-omega_C * (times[-1] + dt))
    assert np.linalg.norm(factorama.LogMapSO3(R_pred @ R_expected.T)) < 0.03

    # Verify LinearVelocityFactor initial_index binding on PoseVariable
    lvf = factorama.LinearVelocityFactor(
        factorama.AUTO_ID, states[0].pose, states[1].pose, states[0].vel, 0.5, 1.0, initial_index=0
    )
    assert lvf.residual_size() == 3


def test_plot_position_kinematic_trajectory():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graph = factorama.FactorGraph()
    s0 = factorama.PositionKinematicState.create(graph, 0.0, np.array([0.0, 0.0, 0.0]))
    s1 = factorama.PositionKinematicState.create(graph, 1.0, np.array([1.0, 2.0, 0.5]))
    factorama.connect_kinematics(graph, s0, s1, factorama.KinematicSigmas.from_pos_random_walk(0.5))

    ax = factorama.PlotFactorGraph(graph, plot_3d=True)
    assert ax is not None
    plt.close("all")
