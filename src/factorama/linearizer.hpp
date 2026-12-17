#pragma once
#include <memory>
#include <stdexcept>
#include <vector>
#include <Eigen/Sparse>
#include "factorama/base_types.hpp"
#include "factorama/graph_layout.hpp"
#include "factorama/parallel_executor.hpp"

namespace factorama
{
    /**
     * @brief Fills in the residual vector and the sparse Jacobian of a factor graph
     *
     * Linearizer owns the sparse Jacobian and its sparsity pattern. build() works out
     * where every block of every factor goes, creates the pattern once, and records
     * where each block starts inside the sparse matrix. compute_residual() and
     * compute_jacobian() then write straight into the existing buffers, so calling
     * them once per optimizer iteration does not rebuild the pattern.
     *
     * @code
     * GraphLayout layout;
     * layout.build(graph_variables, graph_factors);
     * Linearizer linearizer;
     * linearizer.build(layout, graph_factors);
     *
     * Eigen::VectorXd r = linearizer.compute_residual();
     * Eigen::SparseMatrix<double>& J = linearizer.compute_jacobian();
     * @endcode
     */
    class Linearizer
    {
    public:
        /**
         * @brief Work out the sparsity pattern and where each Jacobian block lives
         * @param layout Layout for the same variables and factors
         * @param factors Factors in the order they were added to the graph
         * @throws std::runtime_error if the layout is not valid or a block is inconsistent
         */
        void build(const GraphLayout &layout, const std::vector<std::shared_ptr<Factor>> &factors);

        void clear();

        bool is_built() const { return built_; }

        /**
         * @brief Compute the residual vector into the internal buffer
         * @return Reference to the internal residual vector
         */
        Eigen::VectorXd &compute_residual();

        /**
         * @brief Compute the residual vector into a caller-owned buffer
         */
        void compute_residual(Eigen::VectorXd &result, ParallelExecutor *executor = nullptr);

        /**
         * @brief Compute the sparse Jacobian into the internal matrix
         * @return Reference to the internal sparse Jacobian
         */
        Eigen::SparseMatrix<double> &compute_jacobian(ParallelExecutor *executor = nullptr);

        const Eigen::VectorXd &residual() const;
        const Eigen::SparseMatrix<double> &jacobian() const;

        bool residual_valid() const { return residual_valid_; }
        bool jacobian_valid() const { return jacobian_valid_; }

        /// Sum of 0.5*rho(||r||^2) from the most recent residual computation
        double robust_cost() const { return robust_cost_; }

        /// Sum of 0.5*||r||^2 from the most recent residual computation
        double quadratic_cost() const { return quadratic_cost_; }

    private:
        /**
         * @brief One factor's Jacobian block for one variable
         */
        struct JacobianBlock
        {
            Variable *variable = nullptr;
            int row_base = 0;
            int rows = 0;
            int col_base = 0;
            int cols = 0;

            // Where each column of this block starts inside jacobian_.valuePtr()
            std::vector<int> value_base;
        };

        /**
         * @brief Everything needed to compute one factor's residual and Jacobian
         */
        struct FactorPlan
        {
            Factor *factor = nullptr;
            int residual_index = 0;
            int residual_dim = 0;
            // Variable pointers in the factor's Jacobian order, cached so the per-iteration
            // Jacobian assembly does not have to rebuild the list.
            std::vector<Variable *> variables;
            std::vector<JacobianBlock> blocks;
        };

        void check_built(const char *caller) const;
        void assign_value_positions();

        bool built_ = false;
        bool residual_valid_ = false;
        bool jacobian_valid_ = false;

        int num_values_ = 0;
        int num_residuals_ = 0;

        Eigen::VectorXd residual_;
        Eigen::SparseMatrix<double> jacobian_;
        std::vector<Eigen::VectorXd> kernel_residual_scratch_;
        std::vector<double> worker_quad_cost_;
        std::vector<double> worker_robust_cost_;

        double robust_cost_ = 0.0;
        double quadratic_cost_ = 0.0;

        std::vector<FactorPlan> factor_plans_;
        std::vector<std::vector<Eigen::MatrixXd>> jacobians_scratch_;
    };

} // namespace factorama
