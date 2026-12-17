#include "factorama/factor_graph.hpp"
#include "factorama/marginalization_prior_factor.hpp"
#include <unordered_set>
#include "factorama/numerical_jacobian.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <iostream>

namespace factorama
{
    int FactorGraph::add_variable(const std::shared_ptr<Variable>& variable)
    {
        if (variable == nullptr) {
            throw std::runtime_error("Cannot add null variable to factor graph.");
        }
        if (variable->id() < 0) {
            while (variables_map_.find(next_variable_id_) != variables_map_.end()) {
                ++next_variable_id_;
            }
            variable->id_ = next_variable_id_++;
        } else if (variables_map_.find(variable->id()) != variables_map_.end()) {
            throw std::runtime_error("Variable with ID " + std::to_string(variable->id()) +
                                     " already exists in factor graph. Variable IDs must be unique.");
        }
        variables_map_[variable->id()] = variable;
        variables_vector_.push_back(variable);
        mark_structure_changed();
        return variable->id();
    }

    int FactorGraph::add_factor(const std::shared_ptr<Factor>& factor)
    {
        if (factor == nullptr) {
            throw std::runtime_error("Cannot add null factor to factor graph.");
        }
        if (factor->id() < 0) {
            while (factors_map_.find(next_factor_id_) != factors_map_.end()) {
                ++next_factor_id_;
            }
            factor->id_ = next_factor_id_++;
        } else if (factors_map_.find(factor->id()) != factors_map_.end()) {
            throw std::runtime_error("Factor with ID " + std::to_string(factor->id()) +
                                     " already exists in factor graph. Factor IDs must be unique.");
        }
        factors_map_[factor->id()] = factor;
        factors_.push_back(factor);
        mark_structure_changed();
        return factor->id();
    }

    void FactorGraph::remove_variable(int id)
    {
        auto map_it = variables_map_.find(id);
        if (map_it == variables_map_.end()) {
            throw std::runtime_error("Variable with ID " + std::to_string(id) + " not found in factor graph.");
        }

        for (const auto& factor : factors_) {
            for (const auto& variable : factor->variables()) {
                if (variable != nullptr && variable->id() == id) {
                    throw std::runtime_error("Cannot remove variable " + variable->name() + " (ID " +
                                             std::to_string(id) + ") because factor " + factor->name() + " (ID " +
                                             std::to_string(factor->id()) + ") still uses it.");
                }
            }
        }

        variables_map_.erase(map_it);
        variables_vector_.erase(std::remove_if(variables_vector_.begin(), variables_vector_.end(),
                                               [id](const std::shared_ptr<Variable>& variable) {
                                                   return variable->id() == id;
                                               }),
                                variables_vector_.end());
        mark_structure_changed();
    }
    void FactorGraph::force_remove_variable(int id)
    {
        auto map_it = variables_map_.find(id);
        if (map_it == variables_map_.end()) {
            throw std::runtime_error("Variable with ID " + std::to_string(id) + " not found in factor graph.");
        }

        factors_.erase(std::remove_if(factors_.begin(), factors_.end(),
                                      [this, id](const std::shared_ptr<Factor>& factor) {
                                          for (const auto& variable : factor->variables()) {
                                              if (variable != nullptr && variable->id() == id) {
                                                  factors_map_.erase(factor->id());
                                                  return true;
                                              }
                                          }
                                          return false;
                                      }),
                       factors_.end());

        variables_map_.erase(map_it);
        variables_vector_.erase(std::remove_if(variables_vector_.begin(), variables_vector_.end(),
                                               [id](const std::shared_ptr<Variable>& variable) {
                                                   return variable->id() == id;
                                               }),
                                variables_vector_.end());
        mark_structure_changed();
    }

    std::shared_ptr<MarginalizationPriorFactor> FactorGraph::marginalize_variables(
        const std::vector<int>& variable_ids, double rank_tolerance)
    {
        if (variable_ids.empty()) {
            return nullptr;
        }

        std::unordered_set<int> elim_id_set;
        std::vector<std::shared_ptr<Variable>> elim_vars;
        elim_vars.reserve(variable_ids.size());
        for (int id : variable_ids) {
            auto map_it = variables_map_.find(id);
            if (map_it == variables_map_.end()) {
                throw std::runtime_error("FactorGraph::marginalize_variables: variable ID " +
                                         std::to_string(id) + " not found in factor graph.");
            }
            if (elim_id_set.insert(id).second) {
                elim_vars.push_back(map_it->second);
            }
        }

        // Gather all factors touching any eliminated variable, and all non-constant boundary variables
        std::vector<std::shared_ptr<Factor>> incident_factors;
        std::unordered_set<int> incident_factor_ids;
        std::vector<std::shared_ptr<Variable>> boundary_vars;
        std::unordered_set<int> boundary_id_set;

        for (const auto& factor : factors_) {
            bool touches_elim = false;
            const auto f_vars = factor->variables();
            for (const auto& var : f_vars) {
                if (var != nullptr && elim_id_set.count(var->id()) > 0) {
                    touches_elim = true;
                    break;
                }
            }
            if (!touches_elim) {
                continue;
            }
            incident_factors.push_back(factor);
            incident_factor_ids.insert(factor->id());

            if (!factor->is_enabled()) {
                continue;
            }
            for (const auto& var : f_vars) {
                if (var == nullptr || var->is_constant() || elim_id_set.count(var->id()) > 0) {
                    continue;
                }
                if (boundary_id_set.insert(var->id()).second) {
                    boundary_vars.push_back(var);
                }
            }
        }

        // Compute the Schur-complement prior before mutating the graph (exception-safe)
        auto prior_factor = detail::build_marginalization_prior(
            AUTO_ID, elim_vars, boundary_vars, incident_factors, rank_tolerance);

        // Remove all incident factors
        if (!incident_factor_ids.empty()) {
            for (int fid : incident_factor_ids) {
                factors_map_.erase(fid);
            }
            factors_.erase(std::remove_if(factors_.begin(), factors_.end(),
                                          [&incident_factor_ids](const std::shared_ptr<Factor>& factor) {
                                              return incident_factor_ids.count(factor->id()) > 0;
                                          }),
                           factors_.end());
        }

        // Remove all eliminated variables
        for (int vid : elim_id_set) {
            variables_map_.erase(vid);
        }
        variables_vector_.erase(std::remove_if(variables_vector_.begin(), variables_vector_.end(),
                                               [&elim_id_set](const std::shared_ptr<Variable>& variable) {
                                                   return elim_id_set.count(variable->id()) > 0;
                                               }),
                                variables_vector_.end());

        if (prior_factor != nullptr) {
            add_factor(prior_factor);
        } else {
            mark_structure_changed();
        }
        return prior_factor;
    }

    void FactorGraph::remove_factor(int id)
    {
        auto map_it = factors_map_.find(id);
        if (map_it == factors_map_.end()) {
            throw std::runtime_error("Factor with ID " + std::to_string(id) + " not found in factor graph.");
        }

        factors_map_.erase(map_it);
        factors_.erase(std::remove_if(factors_.begin(), factors_.end(),
                                      [id](const std::shared_ptr<Factor>& factor) { return factor->id() == id; }),
                       factors_.end());
        mark_structure_changed();
    }

    void FactorGraph::mark_structure_changed()
    {
        structure_finalized_ = false;
        jacobian_valid_ = false;
        layout_.clear();
        linearizer_.clear();
    }

    std::shared_ptr<Variable> FactorGraph::get_variable(int id) const
    {
        auto it = variables_map_.find(id);
        return (it != variables_map_.end()) ? it->second : nullptr;
    }

    const std::vector<std::shared_ptr<Variable>>& FactorGraph::get_all_variables() const
    {
        return variables_vector_;
    }

    const std::vector<std::shared_ptr<Factor>>& FactorGraph::get_all_factors() const
    {
        return factors_;
    }

    std::vector<std::shared_ptr<Factor>> FactorGraph::get_factors_for_variable(int variable_id) const
    {
        std::vector<std::shared_ptr<Factor>> result;
        for (const auto& factor : factors_) {
            for (const auto& var : factor->variables()) {
                if (var != nullptr && var->id() == variable_id) {
                    result.push_back(factor);
                    break;
                }
            }
        }
        return result;
    }

    Eigen::VectorXd FactorGraph::get_variable_vector() const
    {
        Eigen::VectorXd x(num_values());
        int offset = 0;
        for (const auto& var : variables_vector_) {
            if (var->is_constant()) {
                continue;
            }
            bool placement_valid = false;
            auto var_placement = variable_placement(var->id(), placement_valid);

            if (!placement_valid) {
                throw std::runtime_error("FactorGraph: Variable placement not found for variable ID " +
                                         std::to_string(var->id()));
            }

            if (var_placement.dim != var->size()) {
                throw std::runtime_error("FactorGraph: Variable size mismatch for ID " + std::to_string(var->id()) +
                                         ". Expected: " + std::to_string(var_placement.dim) +
                                         ", Got: " + std::to_string(var->size()));
            }

            x.segment(offset, var->size()) = var->value();
            offset += var->size();
        }
        return x;
    }

    void FactorGraph::set_variable_values_from_vector(const Eigen::VectorXd& x)
    {
        if (!structure_finalized_) {
            throw std::runtime_error("set_variable_values_from_vector: must call finalize_structure() first");
        }
        if (x.size() != layout_.num_values()) {
            throw std::runtime_error("set_variable_values_from_vector: vector size (" + std::to_string(x.size()) +
                                     ") does not match expected size (" + std::to_string(layout_.num_values()) + ")");
        }

        int offset = 0;
        for (const auto& var : variables_vector_) {
            if (!var->is_constant()) {
                var->set_value_from_vector(x.segment(offset, var->size()));
                offset += var->size();
            }
        }
    }

    void FactorGraph::apply_increment(const Eigen::VectorXd& dx)
    {
        if (!structure_finalized_) {
            throw std::runtime_error("apply_increment: must call finalize_structure() first");
        }

        if (dx.size() != layout_.num_values()) {
            throw std::runtime_error("apply_increment: increment vector size (" + std::to_string(dx.size()) +
                                     ") does not match expected size (" + std::to_string(layout_.num_values()) + ")");
        }

        for (const auto& entry : layout_.variable_placements()) {
            const VariablePlacement& placement = entry.second;
            if (placement.dim == 0) {
                continue;
            }

            if (placement.index + placement.dim > dx.size()) {
                throw std::runtime_error("apply_increment: variable placement exceeds vector bounds for variable " +
                                         std::to_string(placement.variable->id()));
            }

            placement.variable->apply_increment(dx.segment(placement.index, placement.dim));
        }
    }

    Eigen::VectorXd& FactorGraph::compute_full_residual_vector()
    {
        return linearizer_.compute_residual();
    }

    void FactorGraph::compute_full_residual_vector(Eigen::VectorXd& result)
    {
        linearizer_.compute_residual(result);
    }

    void FactorGraph::compute_full_residual_vector(Eigen::VectorXd& result, ParallelExecutor* executor)
    {
        linearizer_.compute_residual(result, executor);
    }

    Eigen::MatrixXd& FactorGraph::compute_full_jacobian_matrix()
    {
        if (!structure_finalized_) {
            throw std::runtime_error("Called 'compute_full_jacobian_matrix' before finalize_structure().");
        }

        if (!jacobian_valid_) {
            cached_jacobian_ = Eigen::MatrixXd::Zero(layout_.num_residuals(), layout_.num_values());
        }

        for (const auto& it : layout_.factor_placements()) {
            auto factor_placement = it.second;
            const auto& factor = factor_placement.factor;
            const int row_offset = factor_placement.residual_index;

            if (!factor->is_enabled()) {
                cached_jacobian_.middleRows(row_offset, factor_placement.residual_dim).setZero();
                continue;
            }

            std::vector<Eigen::MatrixXd> jacobians;
            factor->compute_jacobians(jacobians);

            double row_scale = 1.0;
            if (const ResidualKernel *kernel = factor->kernel().get()) {
                Eigen::VectorXd raw_residual(factor_placement.residual_dim);
                factor->compute_residual(raw_residual);
                row_scale = std::sqrt(kernel->weight(raw_residual.squaredNorm()));
            }

            const auto& variables = factor->variables();

            for (size_t i = 0; i < variables.size(); ++i) {
                const auto& var = variables[i];

                const auto& Ji = jacobians[i];

                if (Ji.rows() == 0 || Ji.cols() == 0) {
                    // empty jacobian. ensure that this variable is meant to be constant, then move on
                    if (!var->is_constant()) {
                        throw std::runtime_error("FactorGraph: Jacobian block empty for non-constant variable: " +
                                                 var->name());
                    }
                    continue;
                }

                bool var_valid = false;
                auto var_placement = variable_placement(var->id(), var_valid);
                if (!var_valid) {
                    throw std::runtime_error("FactorGraph: variable placement not found for variable " +
                                             var->name() + " (ID " + std::to_string(var->id()) + ")");
                }
                int col_offset = var_placement.index;

                // Bounds and dimension validation
                if (row_offset + Ji.rows() > cached_jacobian_.rows() ||
                    col_offset + Ji.cols() > cached_jacobian_.cols()) {
                    throw std::runtime_error("FactorGraph: Jacobian block bounds exceeded. factor " + factor->name() +
                                             ", var " + var->name());
                }

                if (Ji.rows() != factor_placement.residual_dim) {
                    throw std::runtime_error("FactorGraph: Jacobian row mismatch for. factor " + factor->name() +
                                             ", var " + var->name());
                }

                if (Ji.cols() != var_placement.dim) {

                    throw std::runtime_error(
                        "FactorGraph: Jacobian column mismatch. Expected: " + std::to_string(var_placement.dim) +
                        ", actual: " + std::to_string(Ji.cols()) + "factor " + factor->name() + ", var " + var->name());
                }

                cached_jacobian_.block(row_offset, col_offset, Ji.rows(), Ji.cols()) = row_scale * Ji;
            }
        }

        jacobian_valid_ = true;
        return cached_jacobian_;
    }

    void FactorGraph::compute_full_jacobian_and_residual()
    {
        if (!structure_finalized_) {
            throw std::runtime_error("Called 'compute_full_jacobian_and_residual' before finalize_structure().");
        }

        compute_full_jacobian_matrix();
        compute_full_residual_vector();
    }

    void FactorGraph::finalize_structure()
    {
        if (structure_finalized_) {
            bool constness_changed = false;
            for (const auto& var : variables_vector_) {
                bool valid = false;
                const auto placement = layout_.variable_placement(var->id(), valid);
                const int expected_dim = var->is_constant() ? 0 : var->size();
                if (!valid || placement.dim != expected_dim) {
                    constness_changed = true;
                    break;
                }
            }
            if (!constness_changed) {
                return;
            }
        }

        layout_.build(variables_vector_, factors_);
        linearizer_.build(layout_, factors_);
        structure_revision_++;

        // The dense Jacobian cache belongs to the previous structure
        jacobian_valid_ = false;

        structure_finalized_ = true;
    }

    Eigen::SparseMatrix<double>& FactorGraph::compute_sparse_jacobian_matrix()
    {
        return linearizer_.compute_jacobian();
    }

    Eigen::SparseMatrix<double>& FactorGraph::compute_sparse_jacobian_matrix(ParallelExecutor* executor)
    {
        return linearizer_.compute_jacobian(executor);
    }

    void FactorGraph::print_structure(std::ostream& os) const
    {
        if (!structure_finalized_) {
            throw std::runtime_error("Cannot print structure — finalize_structure() hasn't been called.");
        }

        os << "Factor graph structure:\n";
        os << "  Variables: " << variables_vector_.size() << "\n";
        os << "  Factors: " << factors_.size() << "\n";
        os << "  Residuals: " << layout_.num_residuals() << "\n";
        os << "  Values: " << layout_.num_values() << "\n";
    }

    void FactorGraph::print_variables(std::ostream& os) const
    {
        os << "Variables:\n";

        for (const auto& var : variables_vector_) {
            var->print(os);
        }
    }

    void FactorGraph::print_jacobian_and_residual(std::ostream& os, bool detailed)
    {
        compute_full_jacobian_and_residual();
        if (!jacobian_valid_) {
            throw std::runtime_error("Jacobian not valid — call compute_full_jacobian_and_residual() first.");
        }

        os << "Jacobian: " << cached_jacobian_.rows() << " x " << cached_jacobian_.cols() << "\n";

        for (int i = 0; i < cached_jacobian_.cols(); ++i) {
            if (cached_jacobian_.col(i).norm() < 1e-12) {
                os << "  ⚠️  Near-zero column in Jacobian: param " << i << "\n";
            }
        }

        Eigen::JacobiSVD<Eigen::MatrixXd> svd(cached_jacobian_);
        os << "Jacobian rank: " << svd.rank() << "\n";
        os << "Condition estimate: " << svd.singularValues()(0) / svd.singularValues().tail(1)(0) << "\n";

        os << "Residual norm: " << residual().norm() << "\n";

        if (detailed) {
            Eigen::IOFormat fmt(4, 0, ", ", "\n", "[", "]");
            os << "Full Jacobian:\n" << cached_jacobian_.format(fmt) << "\n";
            os << "Full Residual:\n" << residual().format(fmt) << "\n";
        }
    }

    bool FactorGraph::detailed_factor_test(double jacobian_tol, bool verbose, std::ostream& os)
    {
        if (!structure_finalized_) {
            throw std::runtime_error("detailed_factor_test: must call finalize_structure() first");
        }

        if (verbose) {
            os << "\n=== DETAILED FACTOR TEST ===" << std::endl;
            os << "Testing " << factors_.size() << " factors with tolerance " << jacobian_tol << std::endl;
        }

        int num_passed = 0;
        int num_failed = 0;

        for (size_t factor_idx = 0; factor_idx < factors_.size(); ++factor_idx) {
            const auto& factor = factors_[factor_idx];

            // Get analytical jacobians
            std::vector<Eigen::MatrixXd> J_analytic;
            factor->compute_jacobians(J_analytic);

            // Get numerical jacobians
            std::vector<Eigen::MatrixXd> J_numeric;
            ComputeNumericalJacobians(*factor, J_numeric);

            // Compare sizes
            if (J_analytic.size() != J_numeric.size()) {
                if (verbose) {
                    os << "\n--- Factor " << factor_idx << " (" << factor->name() << ", ID=" << factor->id()
                              << ") ---" << std::endl;
                    os << "FAIL: Jacobian count mismatch - analytical: " << J_analytic.size()
                              << ", numerical: " << J_numeric.size() << std::endl;
                }
                num_failed++;
                continue;
            }

            bool factor_passed = true;
            const auto& variables = factor->variables();

            for (size_t var_idx = 0; var_idx < J_analytic.size(); ++var_idx) {
                const auto& var = variables[var_idx];
                const auto& J_a = J_analytic[var_idx];
                const auto& J_n = J_numeric[var_idx];

                // Handle constant variables (empty jacobians)
                if (var->is_constant()) {
                    if (J_a.size() == 0 && J_n.size() == 0) {
                        continue;
                    } else {
                        if (verbose) {
                            if (factor_passed) {
                                os << "\n--- Factor " << factor_idx << " (" << factor->name()
                                          << ", ID=" << factor->id() << ") ---" << std::endl;
                            }
                            os << "  FAIL: Variable " << var_idx << " (" << var->name() << ", ID=" << var->id()
                                      << ") - constant but jacobians not empty" << std::endl;
                        }
                        factor_passed = false;
                        continue;
                    }
                }

                // Check dimensions
                if (J_a.rows() != J_n.rows() || J_a.cols() != J_n.cols()) {
                    if (verbose) {
                        if (factor_passed) {
                            os << "\n--- Factor " << factor_idx << " (" << factor->name()
                                      << ", ID=" << factor->id() << ") ---" << std::endl;
                        }
                        os << "  FAIL: Variable " << var_idx << " (" << var->name() << ", ID=" << var->id()
                                  << ") - dimension mismatch" << std::endl;
                        os << "     Analytical: " << J_a.rows() << "x" << J_a.cols() << std::endl;
                        os << "     Numerical:  " << J_n.rows() << "x" << J_n.cols() << std::endl;
                    }
                    factor_passed = false;
                    continue;
                }

                // Compare values
                Eigen::MatrixXd diff = J_n - J_a; // numerical - analytical
                double max_jacobian_val = J_n.array().abs().maxCoeff();
                double max_error = diff.cwiseAbs().maxCoeff();
                double sum_abs_error = diff.cwiseAbs().sum();

                // Scale the jacobian tolerance based on the actual values detected in the jacobian. This way a tiny
                // jacobian has a smaller tolerance, a huge jacobian has a bigger tolerance Not foolproof (as different
                // sections of a jacobian may be scaled differently) but it helps.
                double scaled_jacobian_tol = std::max(1e-2, max_jacobian_val * jacobian_tol);

                if (max_error >= scaled_jacobian_tol) {
                    if (verbose) {
                        if (factor_passed) {
                            os << "\n--- Factor " << factor_idx << " (" << factor->name()
                                      << ", ID=" << factor->id() << ") ---" << std::endl;
                        }
                        os << "  FAIL: Variable " << var_idx << " (" << var->name() << ", ID=" << var->id()
                                  << ") - jacobian comparison FAILED" << std::endl;

                        os << "     Max error: " << max_error << " (scaled tolerance: " << scaled_jacobian_tol
                                  << " / original tol: " << jacobian_tol << ")" << std::endl;
                        os << "     Sum |error|: " << sum_abs_error << std::endl;

                        // Print detailed jacobian info
                        Eigen::IOFormat fmt(6, 0, ", ", "\n", "[", "]");
                        os << "     Numerical jacobian:\n" << J_n.format(fmt) << std::endl;
                        os << "     Analytical jacobian:\n" << J_a.format(fmt) << std::endl;
                        os << "     Diff (numerical - analytical):\n" << diff.format(fmt) << std::endl;
                    }

                    factor_passed = false;
                }
            }

            if (factor_passed) {
                num_passed++;
            } else {
                num_failed++;
            }
        }

        // Print summary
        os << "\n=== SUMMARY ===" << std::endl;
        os << "Factors passed: " << num_passed << "/" << factors_.size() << std::endl;
        os << "Factors failed: " << num_failed << "/" << factors_.size() << std::endl;

        bool all_passed = (num_failed == 0);
        if (all_passed) {
            os << "ALL FACTORS PASSED!" << std::endl;
        } else {
            os << num_failed << " factors have jacobian issues" << std::endl;
        }

        return all_passed;
    }
} // namespace factorama
