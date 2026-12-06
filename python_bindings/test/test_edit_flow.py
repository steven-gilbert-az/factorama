#!/usr/bin/env python3
"""
Test the build -> optimize -> edit -> optimize workflow from Python.
"""

import numpy as np
import pytest

import factorama


TRUTH = {
    10: np.array([5.0, 0.0, 0.0]),
    11: np.array([3.0, 3.0, 0.0]),
    12: np.array([0.0, 5.0, 0.0]),
}


def bearing_to(pose, landmark_pos):
    p_c = pose.dcm_CW() @ (landmark_pos - pose.pos_W())
    return p_c / np.linalg.norm(p_c)


def optimize(graph):
    settings = factorama.OptimizerSettings()
    settings.method = factorama.OptimizerMethod.LevenbergMarquardt
    settings.max_num_iterations = 20
    settings.step_tolerance = 1e-8
    settings.residual_tolerance = 1e-8

    optimizer = factorama.SparseOptimizer()
    optimizer.setup(graph, settings)
    optimizer.optimize()
    return optimizer


def test_edit_graph_after_optimizing():
    graph = factorama.FactorGraph()

    pose = factorama.PoseVariable(1, np.zeros(6))
    pose.set_constant(True)
    graph.add_variable(pose)

    for landmark_id, truth in TRUTH.items():
        landmark = factorama.LandmarkVariable(landmark_id, truth + np.array([1.0, -0.5, 0.5]))
        graph.add_variable(landmark)
        graph.add_factor(factorama.GenericPriorFactor(100 + landmark_id, landmark, truth, 0.1))
        graph.add_factor(
            factorama.BearingObservationFactor(
                200 + landmark_id, pose, landmark, bearing_to(pose, truth), 0.01
            )
        )

    graph.finalize_structure()
    assert graph.num_values() == 9
    assert graph.num_residuals() == 18

    optimizer = optimize(graph)
    assert optimizer.current_stats.valid
    assert optimizer.current_stats.residual_norm < optimizer.initial_stats.residual_norm

    # Drop landmark 11 and everything attached to it in one call
    graph.force_remove_variable(11)
    assert graph.get_variable(11) is None
    assert not graph.is_structure_finalized()

    # Drop landmark 12 the explicit way: factors first, then the variable
    with pytest.raises(RuntimeError):
        graph.remove_variable(12)  # still referenced by factors 112 and 212
    graph.remove_factor(112)
    graph.remove_factor(212)
    graph.remove_variable(12)

    # Add a new landmark that starts away from its measurements
    new_truth = np.array([4.0, -3.0, 0.0])
    new_landmark = factorama.LandmarkVariable(13, new_truth + np.array([1.0, 1.0, -0.5]))
    initial_error = np.linalg.norm(new_landmark.pos_W() - new_truth)
    graph.add_variable(new_landmark)
    graph.add_factor(factorama.GenericPriorFactor(113, new_landmark, new_truth, 0.1))
    graph.add_factor(
        factorama.BearingObservationFactor(213, pose, new_landmark, bearing_to(pose, new_truth), 0.01)
    )

    graph.finalize_structure()
    assert graph.num_variables() == 3  # pose + landmarks 10 and 13
    assert graph.num_values() == 6
    assert graph.num_residuals() == 12

    optimizer = optimize(graph)
    assert optimizer.current_stats.valid
    assert optimizer.current_stats.residual_norm < optimizer.initial_stats.residual_norm
    assert np.linalg.norm(new_landmark.pos_W() - new_truth) < initial_error

    with pytest.raises(RuntimeError):
        graph.force_remove_variable(999)


if __name__ == "__main__":
    test_edit_graph_after_optimizing()
    print("All tests passed!")
