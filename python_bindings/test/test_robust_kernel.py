#!/usr/bin/env python3
"""
Test that attaching a robust kernel to one factor down-weights an outlier.
"""

import numpy as np

import factorama


def solve(with_kernel):
    graph = factorama.FactorGraph()

    landmark = factorama.LandmarkVariable(1, np.zeros(3))
    graph.add_variable(landmark)

    for i in range(3):
        graph.add_factor(factorama.GenericPriorFactor(10 + i, landmark, np.zeros(3), 1.0))

    outlier = factorama.GenericPriorFactor(20, landmark, np.array([100.0, 0.0, 0.0]), 1.0)
    if with_kernel:
        outlier.set_kernel(factorama.HuberKernel(1.0))
    graph.add_factor(outlier)

    graph.finalize_structure()

    settings = factorama.OptimizerSettings()
    settings.method = factorama.OptimizerMethod.GaussNewton
    settings.max_num_iterations = 50
    settings.step_tolerance = 1e-10
    settings.residual_tolerance = 1e-10

    optimizer = factorama.SparseOptimizer()
    optimizer.setup(graph, settings)
    optimizer.optimize()
    return graph, landmark


def test_plain_least_squares_is_pulled_by_the_outlier():
    graph, landmark = solve(False)

    assert abs(landmark.value()[0] - 25.0) < 1e-6
    assert abs(graph.robust_cost() - graph.quadratic_cost()) < 1e-12


def test_huber_kernel_down_weights_the_outlier():
    graph, landmark = solve(True)

    # Stationarity gives 3*x + (x - 100)/|x - 100| = 0, so x = 1/3
    assert abs(landmark.value()[0] - 1.0 / 3.0) < 1e-5
    assert graph.robust_cost() < graph.quadratic_cost()


if __name__ == "__main__":
    test_plain_least_squares_is_pulled_by_the_outlier()
    test_huber_kernel_down_weights_the_outlier()
    print("All tests passed!")
