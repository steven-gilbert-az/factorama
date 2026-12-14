#pragma once
#include <Eigen/Dense>
#include <vector>
#include <cassert>
#include "factorama/base_types.hpp"

namespace factorama
{

    /**
     * @brief Computes numerical jacobians for any factor using central differences
     *
     * This generic template function computes jacobians by perturbing each variable
     * parameter and observing the change in residual. It works with any factor type
     * that provides the required interface.
     *
     * @param factor The factor to compute jacobians for (will be temporarily modified)
     * @param jacobians_out Output vector containing one jacobian per variable
     * @param epsilon Perturbation step size for numerical differentiation
     *
     * Behavior:
     * - Uses central differences: (f(x+ε) - f(x-ε)) / (2ε) for better accuracy
     * - Handles constant variables by returning empty (0x0) matrices as signals
     * - Always returns same number of jacobians as factor.variables().size()
     * - Jacobians are ordered to match the factor's variables() ordering
     * - Restores all variables to original values after computation ("soft const")
     *
     * Requirements:
     * - FactorT must provide: variables(), compute_residual(), residual_size()
     * - Variables must support: is_constant(), apply_increment(), set_value_from_vector()
     */
    template <typename FactorT>
    void ComputeNumericalJacobians(FactorT& factor, std::vector<Eigen::MatrixXd>& jacobians_out, double epsilon = 1e-6)
    {
        const auto& vars = factor.variables();
        const int num_vars = vars.size();
        const int residual_dim = factor.residual_size();

        Eigen::VectorXd residual0 = factor.compute_residual();
        assert(residual0.size() == residual_dim);

        jacobians_out.resize(num_vars);

        for (int vi = 0; vi < num_vars; ++vi) {
            auto var = vars[vi];

            if (var->is_constant()) {
                // Empty matrix signals constant variable
                jacobians_out[vi] = Eigen::MatrixXd();
            } else {
                const int var_dim = var->size();
                jacobians_out[vi] = Eigen::MatrixXd(residual_dim, var_dim);

                for (int k = 0; k < var_dim; ++k) {
                    // Store original value
                    Eigen::VectorXd x0 = var->value();

                    // Perturbation
                    Eigen::VectorXd dx = Eigen::VectorXd::Zero(var_dim);
                    dx[k] = epsilon;

                    // Apply +epsilon
                    var->apply_increment(dx);
                    Eigen::VectorXd res_plus = factor.compute_residual();

                    // Reset
                    var->set_value_from_vector(x0);

                    // Apply -epsilon
                    var->apply_increment(-dx);
                    Eigen::VectorXd res_minus = factor.compute_residual();

                    // Reset again
                    var->set_value_from_vector(x0);

                    // Central difference
                    jacobians_out[vi].col(k) = (res_plus - res_minus) / (2.0 * epsilon);
                }
            }
        }
    }

    /**
     * @brief Numerically verify that a Variable's `difference_from()` is consistent with `apply_increment()`.
     *
     * Computes the central-difference derivative of `((var ⊕ δ) ⊟ var)` at `δ = 0`, where `⊕` is
     * `apply_increment()` and `⊟` is `difference_from()`. For any full-rank variable parameterization
     * (Euclidean, SO(3), SE(3), SE(2), Sim(3)), this matrix must equal the identity `I`.
     *
     * @param var Variable state at which to evaluate the local consistency Jacobian
     * @param epsilon Central-difference step size
     * @return `var.size() x var.size()` numerical Jacobian matrix
     */
    inline Eigen::MatrixXd ComputeNumericalDifferenceJacobian(const Variable& var, double epsilon = 1e-6)
    {
        const int dim = var.size();
        Eigen::MatrixXd J = Eigen::MatrixXd::Zero(dim, dim);
        for (int k = 0; k < dim; ++k) {
            Eigen::VectorXd step = Eigen::VectorXd::Zero(dim);
            step[k] = epsilon;

            auto plus_var = var.clone();
            plus_var->apply_increment(step);
            const Eigen::VectorXd d_plus = plus_var->difference_from(var);

            auto minus_var = var.clone();
            minus_var->apply_increment(-step);
            const Eigen::VectorXd d_minus = minus_var->difference_from(var);

            J.col(k) = (d_plus - d_minus) / (2.0 * epsilon);
        }
        return J;
    }

} // namespace factorama
