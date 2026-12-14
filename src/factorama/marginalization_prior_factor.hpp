#pragma once

#include <Eigen/Dense>
#include <memory>
#include <string>
#include <vector>
#include "factorama/base_types.hpp"

namespace factorama
{

    /**
     * @brief Linearized multi-variable prior factor produced by Schur-complement marginalization.
     *
     * When old variables (such as past keyframes and exclusive landmarks in a sliding-window
     * smoother) are eliminated from a FactorGraph via `FactorGraph::marginalize_variables()`,
     * their information about the remaining "boundary" variables `B` is summarized into one
     * compact factor:
     *
     *     r(x_B) = J_0 * (x_B ⊟ x_{B,0}) + e_0
     *
     * where:
     * - `x_{B,0}` is the frozen snapshot of each boundary variable at the moment of marginalization,
     * - `x_B ⊟ x_{B,0}` is computed via `Variable::difference_from()` for each boundary variable,
     * - `J_0` (`k x n_B`) is the square-root information Jacobian (`J_0^T J_0 = H_prior`), and
     * - `e_0` (`k x 1`) is the linearized baseline residual (`J_0^T e_0 = g_prior`).
     *
     * The Jacobian with respect to each boundary variable is held constant at `J_0` (standard
     * First-Estimate-Jacobian / FEJ linearization), preserving gauge invariance and keeping
     * marginalization fast and well-conditioned across consecutive sliding-window steps.
     */
    class MarginalizationPriorFactor final : public Factor
    {
    public:
        /**
         * @brief Construct a MarginalizationPriorFactor directly from square-root factors (J_0, e_0).
         * @param id Unique factor ID (or AUTO_ID when adding via FactorGraph)
         * @param boundary_variables Active variables constrained by this prior
         * @param linearization_points Deep-copied snapshots of `boundary_variables` at marginalization time
         * @param J_0 Compact square-root Jacobian (`k x sum(dim(v))`)
         * @param e_0 Compact baseline residual (`k x 1`)
         */
        MarginalizationPriorFactor(int id,
                                   std::vector<std::shared_ptr<Variable>> boundary_variables,
                                   std::vector<std::shared_ptr<Variable>> linearization_points,
                                   Eigen::MatrixXd J_0,
                                   Eigen::VectorXd e_0);

        int residual_size() const override { return static_cast<int>(e_0_.size()); }

        std::vector<std::shared_ptr<Variable>> variables() override { return boundary_variables_; }

        FactorType::FactorTypeEnum type() const override { return FactorType::marginalization_prior; }

        std::string name() const override { return "MarginalizationPriorFactor" + std::to_string(id()); }

        /// Square-root information Jacobian `J_0` (`J_0^T J_0 = H_prior`)
        const Eigen::MatrixXd& sqrt_jacobian() const { return J_0_; }

        /// Linearized baseline residual `e_0` (`J_0^T e_0 = g_prior`)
        const Eigen::VectorXd& baseline_residual() const { return e_0_; }

        /// Frozen snapshots of the boundary variables at marginalization time
        const std::vector<std::shared_ptr<Variable>>& linearization_points() const { return linearization_points_; }

        /// Reconstruct the dense information matrix `H_prior = J_0^T J_0` over the boundary variables
        Eigen::MatrixXd information_matrix() const { return J_0_.transpose() * J_0_; }

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians_out) const override;

    private:
        std::vector<std::shared_ptr<Variable>> boundary_variables_;
        std::vector<std::shared_ptr<Variable>> linearization_points_;
        std::vector<int> col_offsets_;
        int total_boundary_dim_ = 0;
        Eigen::MatrixXd J_0_;
        Eigen::VectorXd e_0_;
    };

    namespace detail
    {
        /**
         * @brief Build a compressed MarginalizationPriorFactor by eliminating `elim_vars` from `incident_factors`.
         *
         * Returns `nullptr` if `boundary_vars` is empty or the resulting Schur-complement
         * information matrix has zero observable rank above `rank_tolerance`.
         */
        std::shared_ptr<MarginalizationPriorFactor> build_marginalization_prior(
            int factor_id,
            const std::vector<std::shared_ptr<Variable>>& elim_vars,
            const std::vector<std::shared_ptr<Variable>>& boundary_vars,
            const std::vector<std::shared_ptr<Factor>>& incident_factors,
            double rank_tolerance);
    } // namespace detail

} // namespace factorama
