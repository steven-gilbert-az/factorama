#include "factorama/graph_layout.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace factorama
{
    void GraphLayout::clear()
    {
        valid_ = false;
        variable_placements_.clear();
        factor_placements_.clear();
        num_values_ = 0;
        num_residuals_ = 0;
    }

    void GraphLayout::build(const std::vector<std::shared_ptr<Variable>> &variables,
                            const std::vector<std::shared_ptr<Factor>> &factors)
    {
        clear();

        int col_offset = 0;
        for (const auto &variable : variables) {
            if (variable == nullptr) {
                throw std::runtime_error("GraphLayout: variable was null");
            }

            VariablePlacement placement;
            placement.variable = variable.get();
            placement.index = col_offset;
            placement.dim = variable->is_constant() ? 0 : variable->size();
            variable_placements_[variable->id()] = placement;
            col_offset += placement.dim;
        }

        int row_offset = 0;
        for (const auto &factor : factors) {
            if (factor == nullptr) {
                throw std::runtime_error("GraphLayout: factor was null");
            }

            FactorPlacement placement;
            placement.factor = factor.get();
            placement.residual_index = row_offset;
            placement.residual_dim = factor->residual_size();
            const auto factor_vars = factor->variables();
            placement.variables.reserve(factor_vars.size());
            for (const auto &v : factor_vars) {
                placement.variables.push_back(v.get());
            }

            std::vector<int> used_variable_ids;
            for (Variable *variable : placement.variables) {
                if (variable == nullptr) {
                    throw std::runtime_error("Factor: " + factor->name() + " variable was null");
                }

                if (variable->is_constant()) {
                    continue;
                }

                if (std::find(used_variable_ids.begin(), used_variable_ids.end(), variable->id()) !=
                    used_variable_ids.end()) {
                    throw std::runtime_error("Factor " + factor->name() + " references variable " +
                                             variable->name() + " more than once");
                }
                used_variable_ids.push_back(variable->id());

                auto it = variable_placements_.find(variable->id());
                if (it == variable_placements_.end()) {
                    throw std::runtime_error("Variable placement not found for variable: " + variable->name() +
                                             ". Variable may not have been added to the factor graph.");
                }

                placement.active_variables.push_back(variable);
                placement.variable_column_indices.push_back(it->second.index);
                placement.variable_dims.push_back(it->second.dim);
            }

            factor_placements_[factor->id()] = placement;
            row_offset += placement.residual_dim;
        }

        num_values_ = col_offset;
        num_residuals_ = row_offset;

        if (num_residuals_ < num_values_) {
            throw std::runtime_error("num residuals - " + std::to_string(num_residuals_) +
                                     ", should be >= num_values - " + std::to_string(num_values_));
        }

        valid_ = true;
    }

    VariablePlacement GraphLayout::variable_placement(int id, bool &valid_out) const
    {
        auto it = variable_placements_.find(id);
        if (it == variable_placements_.end()) {
            valid_out = false;
            return VariablePlacement();
        }
        valid_out = true;
        return it->second;
    }

    FactorPlacement GraphLayout::factor_placement(int id, bool &valid_out) const
    {
        auto it = factor_placements_.find(id);
        if (it == factor_placements_.end()) {
            valid_out = false;
            return FactorPlacement();
        }
        valid_out = true;
        return it->second;
    }

} // namespace factorama
