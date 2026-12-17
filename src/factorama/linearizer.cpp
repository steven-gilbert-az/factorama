#include "factorama/linearizer.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace factorama
{
    void Linearizer::clear()
    {
        built_ = false;
        residual_valid_ = false;
        jacobian_valid_ = false;
        num_values_ = 0;
        num_residuals_ = 0;
        residual_.resize(0);
        jacobian_.resize(0, 0);
        kernel_residual_scratch_.clear();
        worker_quad_cost_.clear();
        worker_robust_cost_.clear();
        robust_cost_ = 0.0;
        quadratic_cost_ = 0.0;
        factor_plans_.clear();
        jacobians_scratch_.clear();
    }

    void Linearizer::build(const GraphLayout &layout, const std::vector<std::shared_ptr<Factor>> &factors)
    {
        clear();

        if (!layout.is_valid()) {
            throw std::runtime_error("Linearizer: build() needs a valid GraphLayout");
        }

        num_values_ = layout.num_values();
        num_residuals_ = layout.num_residuals();

        size_t total_entries = 0;
        factor_plans_.reserve(factors.size());

        for (const auto &factor_ptr : factors) {
            if (factor_ptr == nullptr) {
                throw std::runtime_error("Linearizer: factor was null");
            }

            Factor *factor = factor_ptr.get();

            bool placement_valid = false;
            const FactorPlacement placement = layout.factor_placement(factor->id(), placement_valid);
            if (!placement_valid) {
                throw std::runtime_error("Linearizer: no layout entry for factor " + factor->name() + " (ID " +
                                         std::to_string(factor->id()) + ")");
            }

            FactorPlan plan;
            plan.factor = factor;
            plan.residual_index = placement.residual_index;
            plan.residual_dim = placement.residual_dim;
            plan.variables = placement.variables;

            plan.blocks.reserve(placement.active_variables.size());
            for (size_t i = 0; i < placement.active_variables.size(); ++i) {
                JacobianBlock block;
                block.variable = placement.active_variables[i];
                block.row_base = placement.residual_index;
                block.rows = placement.residual_dim;
                block.col_base = placement.variable_column_indices[i];
                block.cols = placement.variable_dims[i];

                total_entries += static_cast<size_t>(block.rows) * static_cast<size_t>(block.cols);
                plan.blocks.push_back(std::move(block));
            }

            factor_plans_.push_back(std::move(plan));
        }

        // Build the sparsity pattern once: every entry of every block is stored,
        // including entries that happen to be zero.
        std::vector<Eigen::Triplet<double>> entries;
        entries.reserve(total_entries);
        for (const auto &plan : factor_plans_) {
            for (const auto &block : plan.blocks) {
                for (int r = 0; r < block.rows; ++r) {
                    for (int c = 0; c < block.cols; ++c) {
                        entries.emplace_back(block.row_base + r, block.col_base + c, 0.0);
                    }
                }
            }
        }

        jacobian_.resize(num_residuals_, num_values_);
        jacobian_.setFromTriplets(entries.begin(), entries.end());
        jacobian_.makeCompressed();

        assign_value_positions();

        residual_ = Eigen::VectorXd::Zero(num_residuals_);
        jacobians_scratch_.resize(1);

        built_ = true;
    }

    void Linearizer::assign_value_positions()
    {
        const int *outer = jacobian_.outerIndexPtr();
        const int *inner = jacobian_.innerIndexPtr();

        for (auto &plan : factor_plans_) {
            for (auto &block : plan.blocks) {
                block.value_base.assign(block.cols, -1);

                if (block.rows == 0) {
                    continue;
                }

                for (int c = 0; c < block.cols; ++c) {
                    const int column = block.col_base + c;
                    const int column_begin = outer[column];
                    const int column_end = outer[column + 1];

                    const int *first =
                        std::lower_bound(inner + column_begin, inner + column_end, block.row_base);

                    if (first + block.rows > inner + column_end) {
                        throw std::runtime_error("Linearizer: sparse Jacobian is missing rows for factor " +
                                                 plan.factor->name() + ", variable " + block.variable->name());
                    }

                    for (int r = 0; r < block.rows; ++r) {
                        if (first[r] != block.row_base + r) {
                            throw std::runtime_error(
                                "Linearizer: sparse Jacobian pattern is not contiguous for factor " +
                                plan.factor->name() + ", variable " + block.variable->name());
                        }
                    }

                    block.value_base[c] = static_cast<int>(first - inner);
                }
            }
        }
    }

    void Linearizer::check_built(const char *caller) const
    {
        if (!built_) {
            throw std::runtime_error(std::string("Linearizer: ") + caller + " called before build()");
        }
    }

    Eigen::VectorXd &Linearizer::compute_residual()
    {
        compute_residual(residual_);
        residual_valid_ = true;
        return residual_;
    }

    void Linearizer::compute_residual(Eigen::VectorXd &result, ParallelExecutor *executor)
    {
        check_built("compute_residual");

        if (result.size() != num_residuals_) {
            result.resize(num_residuals_);
        }

        constexpr size_t kMinFactorsForParallel = 2048;
        const size_t num_workers = (executor != nullptr) ? std::max<size_t>(1, executor->num_workers()) : 1;
        worker_quad_cost_.assign(num_workers, 0.0);
        worker_robust_cost_.assign(num_workers, 0.0);

        run_parallel_for(executor, factor_plans_.size(), kMinFactorsForParallel,
                         [&](size_t worker_id, size_t begin, size_t end) {
                             double local_quad = 0.0;
                             double local_robust = 0.0;
                             for (size_t idx = begin; idx < end; ++idx) {
                                 const FactorPlan &plan = factor_plans_[idx];
                                 auto segment = result.segment(plan.residual_index, plan.residual_dim);
                                 if (!plan.factor->is_enabled()) {
                                     segment.setZero();
                                     continue;
                                 }
                                 plan.factor->compute_residual(segment);

                                 const double squared_norm = segment.squaredNorm();
                                 local_quad += 0.5 * squared_norm;
                                 local_robust += plan.factor->cost(squared_norm);

                                 if (plan.factor->kernel()) {
                                     segment *= std::sqrt(plan.factor->weight(squared_norm));
                                 }
                             }
                             worker_quad_cost_[worker_id] = local_quad;
                             worker_robust_cost_[worker_id] = local_robust;
                         });

        quadratic_cost_ = 0.0;
        robust_cost_ = 0.0;
        for (size_t w = 0; w < num_workers; ++w) {
            quadratic_cost_ += worker_quad_cost_[w];
            robust_cost_ += worker_robust_cost_[w];
        }
    }

    Eigen::SparseMatrix<double> &Linearizer::compute_jacobian(ParallelExecutor *executor)
    {
        check_built("compute_jacobian");

        constexpr size_t kMinFactorsForParallel = 1500;
        const size_t num_workers = (executor != nullptr) ? std::max<size_t>(1, executor->num_workers()) : 1;
        if (kernel_residual_scratch_.size() < num_workers) {
            kernel_residual_scratch_.resize(num_workers);
        }
        if (jacobians_scratch_.size() < num_workers) {
            jacobians_scratch_.resize(num_workers);
        }

        double *values = jacobian_.valuePtr();

        run_parallel_for(executor, factor_plans_.size(), kMinFactorsForParallel,
                         [&](size_t worker_id, size_t begin, size_t end) {
                             Eigen::VectorXd &kernel_scratch = kernel_residual_scratch_[worker_id];
                             std::vector<Eigen::MatrixXd> &jacobians = jacobians_scratch_[worker_id];
                             for (size_t plan_index = begin; plan_index < end; ++plan_index) {
                                 const FactorPlan &plan = factor_plans_[plan_index];
                                 if (!plan.factor->is_enabled()) {
                                     for (const auto &block : plan.blocks) {
                                         for (int c = 0; c < block.cols; ++c) {
                                             std::fill(values + block.value_base[c],
                                                       values + block.value_base[c] + block.rows, 0.0);
                                         }
                                     }
                                     continue;
                                 }

                                 plan.factor->compute_jacobians(jacobians);

                                 const ResidualKernel *kernel = plan.factor->kernel().get();
                                 double row_scale = 1.0;
                                 if (kernel != nullptr) {
                                     // Evaluate residual directly so compute_jacobian() stays independent of compute_residual() call order.
                                     kernel_scratch.resize(plan.residual_dim);
                                     plan.factor->compute_residual(kernel_scratch);
                                     row_scale = std::sqrt(kernel->weight(kernel_scratch.squaredNorm()));
                                 }

                                 const auto &variables = plan.variables;
                                 if (jacobians.size() < variables.size()) {
                                     throw std::runtime_error("Linearizer: factor " + plan.factor->name() + " returned " +
                                                              std::to_string(jacobians.size()) + " Jacobians for " +
                                                              std::to_string(variables.size()) + " variables");
                                 }

                                 size_t block_index = 0;
                                 for (size_t i = 0; i < variables.size(); ++i) {
                                     const Variable *variable = variables[i];

                                     if (variable->is_constant()) {
                                         if (jacobians[i].size() != 0) {
                                             throw std::runtime_error("Linearizer: constant variable " + variable->name() +
                                                                      " has a non-empty Jacobian in factor " + plan.factor->name());
                                         }
                                         continue;
                                     }

                                     if (block_index >= plan.blocks.size()) {
                                         throw std::runtime_error("Linearizer: factor " + plan.factor->name() +
                                                                  " has more variables than planned Jacobian blocks");
                                     }
                                     const JacobianBlock &block = plan.blocks[block_index++];
                                     const Eigen::MatrixXd &block_jacobian = jacobians[i];

                                     if (block_jacobian.rows() != block.rows || block_jacobian.cols() != block.cols) {
                                         throw std::runtime_error("Linearizer: Jacobian block size mismatch in factor " +
                                                                  plan.factor->name() + ", variable " + variable->name() + ". Expected " +
                                                                  std::to_string(block.rows) + "x" + std::to_string(block.cols) +
                                                                  ", got " + std::to_string(block_jacobian.rows()) + "x" +
                                                                  std::to_string(block_jacobian.cols()));
                                     }

                                     if (block.rows == 0) {
                                         continue;
                                     }

                                     if (kernel == nullptr) {
                                         for (int c = 0; c < block.cols; ++c) {
                                             const double *column = block_jacobian.col(c).data();
                                             std::copy(column, column + block.rows, values + block.value_base[c]);
                                         }
                                     } else {
                                         for (int c = 0; c < block.cols; ++c) {
                                             const double *column = block_jacobian.col(c).data();
                                             double *destination = values + block.value_base[c];
                                             for (int r = 0; r < block.rows; ++r) {
                                                 destination[r] = row_scale * column[r];
                                             }
                                         }
                                     }
                                 }

                                 if (block_index != plan.blocks.size()) {
                                     throw std::runtime_error("Linearizer: factor " + plan.factor->name() +
                                                              " has fewer variables than planned Jacobian blocks");
                                 }
                             }
                         });

        jacobian_valid_ = true;
        return jacobian_;
    }

    const Eigen::VectorXd &Linearizer::residual() const
    {
        if (!residual_valid_) {
            throw std::runtime_error("Linearizer: residual has not been computed yet");
        }
        return residual_;
    }

    const Eigen::SparseMatrix<double> &Linearizer::jacobian() const
    {
        if (!jacobian_valid_) {
            throw std::runtime_error("Linearizer: Jacobian has not been computed yet");
        }
        return jacobian_;
    }

} // namespace factorama
