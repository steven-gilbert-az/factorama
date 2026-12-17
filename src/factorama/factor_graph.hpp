#pragma once
#include <unordered_map>
#include <utility>
#include <vector>
#include <memory>
#include <iostream>
#include <ostream>
#include <type_traits>
#include <Eigen/Sparse>
#include "factorama/base_types.hpp"
#include "factorama/graph_layout.hpp"
#include "factorama/linearizer.hpp"

namespace factorama
{
    class MarginalizationPriorFactor;

    /**
     * @brief Central container for factor graph optimization problems
     *
     * FactorGraph manages variables (poses, landmarks, etc.) and factors (constraints, measurements)
     * for non-linear least squares optimization. Call finalize_structure() after adding all
     * variables and factors, then use with SparseOptimizer for solving.
     *
     * @code
     * FactorGraph graph;
     * graph.add_variable(pose_var);
     * graph.add_factor(measurement_factor);
     * graph.finalize_structure();
     * @endcode
     */
    class FactorGraph
    {
    public:
        FactorGraph() = default;

        /**
         * @brief Add a variable to the factor graph
         * @param variable Shared pointer to any Variable subclass (PoseVariable, PositionVariable, etc.)
         *        If variable->id() < 0 (e.g., AUTO_ID), a unique non-negative ID is assigned automatically.
         * @return The variable's ID in the graph
         */
        int add_variable(const std::shared_ptr<Variable>& variable);

        /**
         * @brief Add a factor (constraint/measurement) to the factor graph
         * @param factor Shared pointer to any Factor subclass (BearingObservationFactor, PriorFactor, etc.)
         *        If factor->id() < 0 (e.g., AUTO_ID), a unique non-negative ID is assigned automatically.
         * @return The factor's ID in the graph
         */
        int add_factor(const std::shared_ptr<Factor>& factor);

        /**
         * @brief Construct a Variable with AUTO_ID, add it to the graph, and return it
         */
        template <typename T, typename... Args>
        std::shared_ptr<T> emplace_variable(Args&&... args)
        {
            static_assert(std::is_base_of_v<Variable, T>, "T must derive from Variable");
            auto var = std::make_shared<T>(AUTO_ID, std::forward<Args>(args)...);
            add_variable(var);
            return var;
        }

        /**
         * @brief Construct a Factor with AUTO_ID, add it to the graph, and return it
         */
        template <typename T, typename... Args>
        std::shared_ptr<T> emplace_factor(Args&&... args)
        {
            static_assert(std::is_base_of_v<Factor, T>, "T must derive from Factor");
            auto factor = std::make_shared<T>(AUTO_ID, std::forward<Args>(args)...);
            add_factor(factor);
            return factor;
        }

        /**
         * @brief Remove a variable from the graph
         * @param id Variable ID
         * @throws std::runtime_error if the variable is not in the graph or is still used by a factor
         */
        void remove_variable(int id);

        /**
         * @brief Remove a variable and every factor that references it
         * @param id Variable ID
         * @throws std::runtime_error if the variable is not in the graph
         */
        void force_remove_variable(int id);

        /**
         * @brief Marginalize a set of variables out of the graph using a Schur-complement prior.
         *
         * Linearizes every enabled factor touching `variable_ids` at the current variable states,
         * computes the Schur complement onto the remaining active boundary variables, removes all
         * specified variables and their incident factors, and—if non-zero information remains on
         * the boundary—adds a single compressed `MarginalizationPriorFactor`.
         *
         * Existing `MarginalizationPriorFactor`s that share any variable with `variable_ids` are
         * automatically absorbed and rolled into the new single prior. If the eliminated variables
         * are disconnected or carry zero observable information onto remaining variables, they are
         * removed cleanly and `nullptr` is returned.
         *
         * @param variable_ids IDs of variables to marginalize out
         * @param rank_tolerance Relative/absolute eigenvalue cutoff for pseudo-inverse and compression
         * @return The newly added MarginalizationPriorFactor, or nullptr if no prior was needed
         * @throws std::runtime_error if any ID in `variable_ids` is not in the graph
         */
        std::shared_ptr<MarginalizationPriorFactor> marginalize_variables(
            const std::vector<int>& variable_ids, double rank_tolerance = 1e-9);

        /**
         * @brief Remove a factor from the graph
         * @param id Factor ID
         * @throws std::runtime_error if the factor is not in the graph
         */
        void remove_factor(int id);

        /**
         * @brief Finalize the graph structure for optimization
         * Must be called after adding or removing variables and factors, before optimization.
         * Does nothing if the structure has not changed since the last call.
         */
        void finalize_structure();

        /**
         * @brief Compute residual vector for all factors
         * @return Reference to computed residual vector
         */
        Eigen::VectorXd& compute_full_residual_vector();
        void compute_full_residual_vector(Eigen::VectorXd& result);
        void compute_full_residual_vector(Eigen::VectorXd& result, ParallelExecutor* executor);

        /**
         * @brief Compute dense Jacobian matrix
         * @return Reference to computed Jacobian matrix
         */
        Eigen::MatrixXd& compute_full_jacobian_matrix();

        /**
         * @brief Compute sparse Jacobian matrix (more efficient for large problems)
         * @return Reference to computed sparse Jacobian matrix
         */
        Eigen::SparseMatrix<double>& compute_sparse_jacobian_matrix();
        Eigen::SparseMatrix<double>& compute_sparse_jacobian_matrix(ParallelExecutor* executor);

        /**
         * @brief Compute both Jacobian and residual in one call
         */
        void compute_full_jacobian_and_residual();

        /**
         * @brief Get variable by ID
         * @param id Variable ID
         * @return Pointer to variable or nullptr if not found
         */
        std::shared_ptr<Variable> get_variable(int id) const;

        /**
         * @brief Get all variables in the graph
         * @return Vector of shared pointers to all variables
         */
        const std::vector<std::shared_ptr<Variable>>& get_all_variables() const;

        /**
         * @brief Get all factors in the graph
         * @return Vector of shared pointers to all factors
         */
        const std::vector<std::shared_ptr<Factor>>& get_all_factors() const;

        /**
         * @brief Return all factors currently in the graph that reference the given variable ID
         * @param variable_id Variable ID to query
         * @return Vector of attached factors in graph insertion order
         */
        std::vector<std::shared_ptr<Factor>> get_factors_for_variable(int variable_id) const;

        /**
         * @brief Get current variable values as a single vector
         * @return Concatenated vector of all variable values
         */
        Eigen::VectorXd get_variable_vector() const;

        /**
         * @brief Set all variable values from a concatenated vector
         * @param x Vector containing new values for all variables
         */
        void set_variable_values_from_vector(const Eigen::VectorXd& x);

        /**
         * @brief Apply optimization increment to all variables
         * @param dx Increment vector (typically from optimizer)
         */
        void apply_increment(const Eigen::VectorXd& dx);

        // Safe public access to cached results
        const Eigen::MatrixXd& jacobian() const
        {
            if (!jacobian_valid_) {
                throw std::runtime_error("Jacobian not valid — call compute_full_jacobian_and_residual() first.");
            }
            return cached_jacobian_;
        }

        const Eigen::SparseMatrix<double>& sparse_jacobian() const
        {
            return linearizer_.jacobian();
        }

        const Eigen::VectorXd& residual() const
        {
            return linearizer_.residual();
        }

        /// Robust cost 0.5*sum(rho(||r||^2)) from the most recent residual computation
        double robust_cost() const { return linearizer_.robust_cost(); }

        /// Ordinary least-squares cost 0.5*||r||^2 from the most recent residual computation
        double quadratic_cost() const { return linearizer_.quadratic_cost(); }

        bool jacobian_valid() const { return jacobian_valid_; }
        bool sparse_jacobian_valid() const { return linearizer_.jacobian_valid(); }
        bool residual_valid() const { return linearizer_.residual_valid(); }

        // Type-safe variable lookup
        template <typename T>
        std::vector<std::shared_ptr<T>> get_variables_of_type() const
        {
            std::vector<std::shared_ptr<T>> result;
            for (const auto& var : variables_vector_) {
                if (auto casted = std::dynamic_pointer_cast<T>(var)) {
                    result.push_back(casted);
                }
            }
            return result;
        }

        // Print helpers
        void print_structure(std::ostream& os = std::cout) const;
        void print_variables(std::ostream& os = std::cout) const;
        void print_jacobian_and_residual(std::ostream& os, bool detailed = false);
        void print_jacobian_and_residual(bool detailed = false) { print_jacobian_and_residual(std::cout, detailed); }

        // Basic stats
        int num_variables() const { return static_cast<int>(variables_vector_.size()); }
        int num_values() const { return layout_.num_values(); }
        int num_residuals() const { return layout_.num_residuals(); }

        bool is_structure_finalized() const { return structure_finalized_; }

        /**
         * @brief Counts how many times the layout has been rebuilt
         *
         * Changes when variables or factors are added or removed and the structure is
         * finalized again. Solvers use it to tell whether their saved setup is still useful.
         */
        int structure_revision() const { return structure_revision_; }

        const GraphLayout &layout() const { return layout_; }

        void set_verbose(bool verbose) { verbose_ = verbose; }

        VariablePlacement variable_placement(int id, bool &valid_out) const
        {
            return layout_.variable_placement(id, valid_out);
        }

        FactorPlacement factor_placement(int id, bool &valid_out) const
        {
            return layout_.factor_placement(id, valid_out);
        }

        const std::unordered_map<int, VariablePlacement> &variable_placement_map() const
        {
            return layout_.variable_placements();
        }

        const std::unordered_map<int, FactorPlacement> &factor_placement_map() const
        {
            return layout_.factor_placements();
        }

        // detailed_factor_test:
        // Test all factors to ensure that they seem healthy.
        // will return pass/fail, and will print out detailed
        // diagnostic info
        bool detailed_factor_test(double jacobian_tol, bool verbose = false, std::ostream& os = std::cout);

    private:
        // Main storage - vector (like an array) and map
        //    variables_vector_, factors_ - shared_ptr, will manage memory
        //    variables_map_, factors_map_  - will store bare ptr, doesn't need to manage memory
        std::unordered_map<int, std::shared_ptr<Variable>> variables_map_;
        std::vector<std::shared_ptr<Variable>> variables_vector_;
        std::unordered_map<int, std::shared_ptr<Factor>> factors_map_;
        std::vector<std::shared_ptr<Factor>> factors_;

        // Structure bookkeeping
        int next_variable_id_ = 0;
        int next_factor_id_ = 0;
        bool structure_finalized_ = false;
        int structure_revision_ = 0;
        GraphLayout layout_;
        Linearizer linearizer_;

        // Cached dense computation (kept as a reference implementation)
        Eigen::MatrixXd cached_jacobian_;
        bool jacobian_valid_ = false;

        // Misc
        bool verbose_ = false;

        // Mark the layout, linearizer, and caches as out of date after an edit
        void mark_structure_changed();
    };

} // namespace factorama
