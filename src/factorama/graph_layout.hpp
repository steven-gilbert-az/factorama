#pragma once
#include <memory>
#include <unordered_map>
#include <vector>
#include "factorama/base_types.hpp"

namespace factorama
{
    /**
     * @brief Where a variable sits inside the global parameter vector
     */
    struct VariablePlacement
    {
        Variable *variable = nullptr;
        int index = 0; // Start column in the Jacobian
        int dim = 0;   // Variable dimension (0 for constant variables)
    };

    /**
     * @brief Where a factor's residuals sit inside the global residual vector
     */
    struct FactorPlacement
    {
        Factor *factor = nullptr;
        int residual_index = 0; // Start row in the residual vector
        int residual_dim = 0;

        /// All variables in the factor's Jacobian order (including constant variables)
        std::vector<Variable *> variables;
        /// Non-constant variables aligned with variable_column_indices and variable_dims
        std::vector<Variable *> active_variables;
        std::vector<int> variable_column_indices;
        std::vector<int> variable_dims;
    };

    /**
     * @brief Works out where every variable and factor goes in the big vector and matrix
     *
     * GraphLayout only describes the problem: it does not compute residuals or Jacobians.
     * Build it once with build() after all variables and factors have been added. It
     * checks that every variable used by a factor is registered in the graph.
     */
    class GraphLayout
    {
    public:
        /**
         * @brief Build the layout from the graph's variables and factors
         * @throws std::runtime_error if a variable is null or missing from the graph
         */
        void build(const std::vector<std::shared_ptr<Variable>> &variables,
                   const std::vector<std::shared_ptr<Factor>> &factors);

        void clear();

        bool is_valid() const { return valid_; }

        int num_values() const { return num_values_; }
        int num_residuals() const { return num_residuals_; }

        VariablePlacement variable_placement(int id, bool &valid_out) const;
        FactorPlacement factor_placement(int id, bool &valid_out) const;

        const std::unordered_map<int, VariablePlacement> &variable_placements() const { return variable_placements_; }
        const std::unordered_map<int, FactorPlacement> &factor_placements() const { return factor_placements_; }

    private:
        bool valid_ = false;
        std::unordered_map<int, VariablePlacement> variable_placements_;
        std::unordered_map<int, FactorPlacement> factor_placements_;
        int num_values_ = 0;
        int num_residuals_ = 0;
    };

} // namespace factorama
