#include "factorama/sparse_optimizer.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <chrono>

namespace factorama
{
    namespace
    {
        constexpr double MIN_HESSIAN_DIAGONAL = 1e-14;
        constexpr double MAX_CONDITION_ESTIMATE = 1e12;
        constexpr double MIN_MARQUARDT_DIAGONAL = 1e-6;

        /// Conditioning of the normal equations, estimated from the LDLT diagonal
        struct HessianCondition
        {
            double min_diag = 0.0;
            double max_diag = 0.0;

            bool is_singular() const { return min_diag < MIN_HESSIAN_DIAGONAL; }
            double condition_estimate() const { return max_diag / min_diag; }
            bool is_ill_conditioned() const { return condition_estimate() > MAX_CONDITION_ESTIMATE; }
            bool is_usable() const { return !is_singular() && !is_ill_conditioned(); }
        };

        HessianCondition assess_hessian_condition(const Eigen::VectorXd& diagonal)
        {
            if (diagonal.size() == 0) {
                return {0.0, 0.0};
            }
            const Eigen::VectorXd abs_diagonal = diagonal.cwiseAbs();
            return {abs_diagonal.minCoeff(), abs_diagonal.maxCoeff()};
        }
    } // namespace

    ParallelExecutor* SparseOptimizer::active_executor()
    {
        if (settings_.executor != nullptr) {
            return settings_.executor;
        }
        size_t requested = 1;
        if (settings_.num_threads == 0) {
            const unsigned int hw = std::thread::hardware_concurrency();
            requested = hw > 0 ? static_cast<size_t>(hw) : 1;
        } else if (settings_.num_threads > 1) {
            requested = static_cast<size_t>(settings_.num_threads);
        }
        if (requested <= 1) {
            return nullptr;
        }
        if (!owned_executor_ || owned_executor_threads_ != requested) {
            owned_executor_ = std::make_unique<ThreadPoolExecutor>(requested);
            owned_executor_threads_ = requested;
        }
        return owned_executor_.get();
    }

    void SparseOptimizer::single_step_gauss_newton()
    {
        if (!graph_) {
            throw std::runtime_error("[SparseOptimizer] No factor graph set.");
        }

        const auto t_start = std::chrono::steady_clock::now();
        ParallelExecutor* exec = active_executor();

        // Step 1: Compute residual and Jacobian. The residual for the current variable values is
        // usually already available from the end of the previous step.
        if (!residual1_valid_) {
            residual_stopwatch_.start();
            graph_->compute_full_residual_vector(residual1_, exec);
            residual_stopwatch_.stop();
            residual1_valid_ = true;
        }
        jacobian_stopwatch_.start();
        const Eigen::SparseMatrix<double>& J = graph_->compute_sparse_jacobian_matrix(exec);
        jacobian_stopwatch_.stop();

        // Step 2 & 3: Form and solve normal equations (Schur complement or full sparse LDLT)
        Eigen::VectorXd dx;
        const bool use_schur =
            (settings_.linear_solver == LinearSolverType::SchurComplement) &&
            schur_solver_.prepare_structure(*graph_, J);

        if (use_schur) {
            hessian_stopwatch_.start();
            schur_solver_.assemble(J, residual1_, exec);
            hessian_stopwatch_.stop();

            double min_diag = 0.0;
            double max_diag = 0.0;
            solve_stopwatch_.start();
            const SchurSolveStatus schur_status = schur_solver_.solve(0.0, dx, &min_diag, &max_diag, exec);
            solve_stopwatch_.stop();

            if (schur_status == SchurSolveStatus::SINGULAR) {
                current_stats_.valid = false;
                current_stats_.status = OptimizerStatus::SINGULAR_HESSIAN;
                if (should_log()) {
                    *log_stream_ << "[SparseOptimizer] Schur Hessian is singular (min diagonal = " << min_diag << ")\n";
                }
                return;
            }
            if (schur_status == SchurSolveStatus::ILL_CONDITIONED) {
                current_stats_.valid = false;
                current_stats_.status = OptimizerStatus::ILL_CONDITIONED;
                if (should_log()) {
                    *log_stream_ << "[SparseOptimizer] Schur Hessian is ill-conditioned (condition estimate = "
                              << (min_diag > 0.0 ? max_diag / min_diag : 0.0) << ")\n";
                }
                return;
            }
            if (schur_status != SchurSolveStatus::SUCCESS) {
                current_stats_.valid = false;
                current_stats_.status = OptimizerStatus::FAILED;
                if (should_log()) {
                    *log_stream_ << "[SparseOptimizer] Schur complement solve failed.\n";
                }
                return;
            }
        } else {
            hessian_stopwatch_.start();
            H_ = J.transpose() * J;
            b_.noalias() = J.transpose() * residual1_;
            b_ *= -1.0;
            hessian_stopwatch_.stop();

            // Step 3: Solve H dx = b using sparse LDLT
            solve_stopwatch_.start();
            solver_cache_.update(H_, graph_->structure_revision());
            if (solver_cache_.info() != Eigen::Success) {
                current_stats_.valid = false;
                current_stats_.status = OptimizerStatus::FAILED;
                if (should_log()) {
                    *log_stream_ << "[SparseOptimizer] Sparse Cholesky factorization failed.\n";
                }
                return;
            }

            // Check for singular/ill-conditioned matrix via diagonal elements
            const HessianCondition condition = assess_hessian_condition(solver_cache_.vectorD());
            solve_stopwatch_.stop();

            if (condition.is_singular()) {
                current_stats_.valid = false;
                current_stats_.status = OptimizerStatus::SINGULAR_HESSIAN;
                if (should_log()) {
                    *log_stream_ << "[SparseOptimizer] Hessian is singular (min diagonal = " << condition.min_diag << ")\n";
                }
                return;
            }

            // Check condition number estimate: max/min diagonal ratio
            if (condition.is_ill_conditioned()) {
                current_stats_.valid = false;
                current_stats_.status = OptimizerStatus::ILL_CONDITIONED;
                if (should_log()) {
                    *log_stream_ << "[SparseOptimizer] Hessian is ill-conditioned (condition estimate = "
                              << condition.condition_estimate() << ")\n";
                }
                return;
            }

            dx = solver_cache_.solve(b_);
            if (solver_cache_.info() != Eigen::Success) {
                current_stats_.valid = false;
                current_stats_.status = OptimizerStatus::FAILED;
                if (should_log()) {
                    *log_stream_ << "[SparseOptimizer] Failed to solve linear system.\n";
                }
                return;
            }
        }

        dx *= settings_.learning_rate;

        // Step 4: Apply increment
        update_vars_stopwatch_.start();
        graph_->apply_increment(dx);
        update_vars_stopwatch_.stop();

        // Step 5: Compute updated residual and update statistics
        residual_stopwatch_.start();
        graph_->compute_full_residual_vector(residual2_, exec);
        residual_stopwatch_.stop();
        current_stats_.delta_norm = dx.norm();
        current_stats_.chi2 = 2.0 * graph_->robust_cost();
        current_stats_.residual_norm = residual2_.norm();
        current_stats_.current_iteration++;

        // Step 6: Optional verbose logging
        if (should_log()) {
            const auto t_end = std::chrono::steady_clock::now();
            auto micros = [](auto duration) {
                return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
            };

            *log_stream_ << "\n[SparseGN] Iteration " << current_stats_.current_iteration << " Summary:\n";
            *log_stream_ << "  Initial residual norm: " << residual1_.norm() << "\n";
            *log_stream_ << "  Final residual norm:   " << current_stats_.residual_norm << "\n";
            *log_stream_ << "  Step norm (||dx||):    " << current_stats_.delta_norm << "\n";
            *log_stream_ << "  chi²:                  " << current_stats_.chi2 << "\n";
            const double total_entries = static_cast<double>(J.rows()) * static_cast<double>(J.cols());
            const double density = (total_entries > 0.0) ? (100.0 * J.nonZeros() / total_entries) : 0.0;
            *log_stream_ << "  J: " << J.rows() << " x " << J.cols() << " | nnz = " << J.nonZeros()
                      << " | density = " << density << " %\n";
            *log_stream_ << "  Total time:            " << micros(t_end - t_start) << " us\n";
        }

        // residual2_ belongs to the new state, so use it as the next step's starting residual
        residual1_.swap(residual2_);
    }

    void SparseOptimizer::setup(std::shared_ptr<FactorGraph> graph_ptr, const OptimizerSettings& settings)
    {
        settings_ = settings;

        // A different graph needs a fresh pattern analysis
        if (graph_.get() != graph_ptr.get()) {
            solver_cache_.invalidate();
            schur_solver_.invalidate();
        }

        graph_ = graph_ptr;
        optimization_complete_ = false;
        residual1_valid_ = false;
        cached_hessian_valid_for_covariance_est_ = false;
        selected_inverse_.clear();
        // Lazily initialize owned worker pool here so thread startup is amortized outside optimize()
        (void)active_executor();
    }

    void SparseOptimizer::optimize()
    {
        if (!graph_) {
            throw std::runtime_error("[SparseOptimizer] No factor graph set.");
        }

        cached_hessian_valid_for_covariance_est_ = false;
        selected_inverse_.clear();

        // Ensure the graph structure is finalized before we build the normal equations
        if (!graph_->is_structure_finalized()) {
            graph_->finalize_structure();
        }

        // Initialize stats
        current_stats_ = OptimizerStats{};
        current_stats_.valid = true;
        current_stats_.status = OptimizerStatus::RUNNING;
        current_stats_.current_iteration = 0;

        residual_stopwatch_.reset();
        jacobian_stopwatch_.reset();
        hessian_stopwatch_.reset();
        solve_stopwatch_.reset();
        update_vars_stopwatch_.reset();
        schur_solver_.reset_timings();
        timings_ = OptimizerTimings{};

        // Store the initial residual for convergence checking. The first step reuses it.
        ParallelExecutor* exec = active_executor();
        graph_->compute_full_residual_vector(residual1_, exec);
        residual1_valid_ = true;
        current_stats_.residual_norm = residual1_.norm();
        current_stats_.chi2 = 2.0 * graph_->robust_cost();

        initial_stats_ = current_stats_;

        // Nothing to optimize if every variable is constant
        if (graph_->num_values() == 0) {
            current_stats_.status = OptimizerStatus::SUCCESS;
            optimization_complete_ = true;
            return;
        }

        if (should_log()) {
            *log_stream_ << "\n=== SparseOptimizer Starting ===\n";
            *log_stream_ << "Algorithm: "
                      << (settings_.method == OptimizerMethod::GaussNewton ? "Gauss-Newton" : "Levenberg-Marquardt")
                      << "\n";
            *log_stream_ << "Max iterations: " << settings_.max_num_iterations << "\n";
            *log_stream_ << "Initial residual norm: " << initial_stats_.residual_norm << "\n";
            *log_stream_ << "Initial chi²: " << initial_stats_.chi2 << "\n";
            *log_stream_ << "Step tolerance: " << settings_.step_tolerance << "\n";
            *log_stream_ << "Residual tolerance: " << settings_.residual_tolerance << "\n";
            *log_stream_ << "Learning rate: " << settings_.learning_rate << "\n";
            *log_stream_ << "=================================\n";
        }

        auto start_time = std::chrono::high_resolution_clock::now();

        // Main optimization loop (following SPARSE METHOD 2 pattern)
        for (size_t i = 0; i < settings_.max_num_iterations; ++i) {
            if (stop_requested()) {
                current_stats_.status = OptimizerStatus::STOPPED;
                if (should_log()) {
                    *log_stream_ << "[SparseOptimizer] Stopped early via stop_flag before iteration " << i << ".\n";
                }
                break;
            }

            bool verbose_iteration = should_log() && (i < 2 || i == settings_.max_num_iterations - 1);

            if (verbose_iteration) {
                *log_stream_ << "\n#### Iteration " << i << " ####\n";
            }

            // Store previous stats for convergence checking
            auto prev_stats = current_stats_;

            // Perform one optimization step based on selected method
            try {
                if (settings_.method == OptimizerMethod::GaussNewton) {
                    single_step_gauss_newton();
                } else {
                    single_step_levenberg_marquardt();
                }
            } catch (const std::exception& e) {
                if (should_log()) {
                    *log_stream_ << "[SparseOptimizer] Error in iteration " << i << ": " << e.what() << std::endl;
                }
                current_stats_.valid = false;
                current_stats_.status = OptimizerStatus::FAILED;
                break;
            }

            // Check if step stopped early or failed due to matrix issues
            if (current_stats_.status == OptimizerStatus::STOPPED) {
                break;
            }
            if (current_stats_.status == OptimizerStatus::SINGULAR_HESSIAN ||
                current_stats_.status == OptimizerStatus::ILL_CONDITIONED ||
                current_stats_.status == OptimizerStatus::FAILED) {
                if (should_log()) {
                    *log_stream_ << "[SparseOptimizer] Stopping optimization due to error status.\n";
                }
                break;
            }

            if (!settings_.force_all_iterations) {
                // Check convergence based on step norm
                if (current_stats_.delta_norm < settings_.step_tolerance) {
                    if (should_log()) {
                        *log_stream_ << "[SparseOptimizer] Converged: Step norm (" << current_stats_.delta_norm
                                  << ") below tolerance (" << settings_.step_tolerance << ")\n";
                    }
                    current_stats_.status = OptimizerStatus::SUCCESS;
                    break;
                }

                // Check convergence based on objective cost improvement (equals residual_norm without kernels)
                const double prev_cost_norm = std::sqrt(std::max(0.0, prev_stats.chi2));
                const double current_cost_norm = std::sqrt(std::max(0.0, current_stats_.chi2));
                const double initial_cost_norm = std::sqrt(std::max(0.0, initial_stats_.chi2));
                const double residual_improvement = prev_cost_norm - current_cost_norm;

                if (residual_improvement < 0.0) {
                    // TODO: revert the update if the residual went up
                    if (should_log()) {
                        *log_stream_ << "[SparseOptimizer] Aborted: residual went up - residual improvement: "
                                  << residual_improvement << std::endl;
                    }
                    // Check if we've diverged beyond the initial state
                    if (current_cost_norm >= initial_cost_norm) {
                        current_stats_.status = OptimizerStatus::DIVERGED;
                    } else {
                        current_stats_.status = OptimizerStatus::SUCCESS;
                    }
                    break;
                } else if (residual_improvement < settings_.residual_tolerance) {
                    if (should_log()) {
                        *log_stream_ << "[SparseOptimizer] Converged: Residual improvement (" << residual_improvement
                                  << ") below tolerance (" << settings_.residual_tolerance << ")\n";
                    }
                    current_stats_.status = OptimizerStatus::SUCCESS;
                    break;
                }

                // Check for divergence
                if (current_cost_norm > 10.0 * initial_cost_norm) {
                    if (should_log()) {
                        *log_stream_ << "[SparseOptimizer] Diverged: Residual norm too large ("
                                  << current_cost_norm << " > 10 * " << initial_cost_norm
                                  << ")\n";
                    }
                    current_stats_.valid = false;
                    current_stats_.status = OptimizerStatus::DIVERGED;
                    break;
                }
            }
        }

        auto end_time = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed_sec = end_time - start_time;

        timings_.total_s = elapsed_sec.count();
        timings_.residual_s = residual_stopwatch_.elapsed();
        timings_.jacobian_s = jacobian_stopwatch_.elapsed();
        timings_.hessian_s = hessian_stopwatch_.elapsed();
        timings_.solve_s = solve_stopwatch_.elapsed();
        timings_.update_vars_s = update_vars_stopwatch_.elapsed();
        timings_.schur = schur_solver_.timings();

        // Set final status if still RUNNING (max iterations reached)
        if (current_stats_.status == OptimizerStatus::RUNNING) {
            current_stats_.status = OptimizerStatus::SUCCESS;
        }

        if (should_log()) {
            *log_stream_ << "\n=== SparseOptimizer Summary ===\n";
            *log_stream_ << "Total iterations: " << current_stats_.current_iteration << "\n";
            *log_stream_ << "Final residual norm: " << current_stats_.residual_norm << "\n";
            *log_stream_ << "Final chi²: " << current_stats_.chi2 << "\n";
            *log_stream_ << "Final step norm: " << current_stats_.delta_norm << "\n";
            *log_stream_ << "Residual improvement: " << (initial_stats_.residual_norm - current_stats_.residual_norm)
                      << "\n";
            *log_stream_ << "Relative improvement: "
                      << (initial_stats_.residual_norm > 0
                              ? (initial_stats_.residual_norm - current_stats_.residual_norm) /
                                    initial_stats_.residual_norm * 100.0
                              : 0.0)
                      << " %\n";
            *log_stream_ << "Total time: " << timings_.total_s << " seconds\n";
            *log_stream_ << "Detailed times:" << std::endl;
            *log_stream_ << "  residual: " << timings_.residual_s * 1e6 << "us" << std::endl;
            *log_stream_ << "  jacobian: " << timings_.jacobian_s * 1e6 << "us" << std::endl;
            *log_stream_ << "  hessian: " << timings_.hessian_s * 1e6 << "us" << std::endl;
            *log_stream_ << "  solve: " << timings_.solve_s * 1e6 << "us" << std::endl;
            *log_stream_ << "  update_vars: " << timings_.update_vars_s * 1e6 << "us" << std::endl;
            if (timings_.schur.valid) {
                *log_stream_ << "  schur (calls=" << timings_.schur.solve_calls << "):"
                          << " prepare=" << timings_.schur.prepare_s * 1e6 << "us"
                          << " assemble=" << timings_.schur.assemble_s * 1e6 << "us"
                          << " eliminate=" << timings_.schur.eliminate_s * 1e6 << "us"
                          << " reduced_solve=" << timings_.schur.reduced_solve_s * 1e6 << "us"
                          << " backsub=" << timings_.schur.backsub_s * 1e6 << "us" << std::endl;
            }
            *log_stream_ << "Optimization " << (current_stats_.valid ? "SUCCESS" : "FAILED") << "\n";
            *log_stream_ << "Status: " << static_cast<int>(current_stats_.status) << "\n";
            *log_stream_ << "===============================\n";
        }

        optimization_complete_ = true;
    }

    void SparseOptimizer::single_step_levenberg_marquardt()
    {
        if (!graph_) {
            throw std::runtime_error("[SparseOptimizer] No factor graph set.");
        }

        const auto t_start = std::chrono::steady_clock::now();
        ParallelExecutor* exec = active_executor();

        // Step 1: Compute residual and Jacobian. The residual is usually already current.
        if (!residual1_valid_) {
            residual_stopwatch_.start();
            graph_->compute_full_residual_vector(residual1_, exec);
            residual_stopwatch_.stop();
            residual1_valid_ = true;
        }

        jacobian_stopwatch_.start();
        const Eigen::SparseMatrix<double>& J = graph_->compute_sparse_jacobian_matrix(exec);
        jacobian_stopwatch_.stop();

        double current_cost = graph_->robust_cost();

        // Initialize damping parameter if this is the first iteration
        if (current_stats_.current_iteration == 0) {
            current_stats_.damping_parameter = settings_.initial_lambda;
        }

        // The normal equations only change when the variables change, not when the damping
        // changes, so build them once and adjust only the diagonal for each retry.
        const bool use_schur =
            (settings_.linear_solver == LinearSolverType::SchurComplement) &&
            schur_solver_.prepare_structure(*graph_, J);

        hessian_stopwatch_.start();
        if (use_schur) {
            schur_solver_.assemble(J, residual1_, exec);
        } else {
            H_ = J.transpose() * J;
            b_.noalias() = J.transpose() * residual1_;
            b_ *= -1.0;
        }
        hessian_stopwatch_.stop();

        // First-order optimality check before solving: ||J^T r||_inf <= gradient_tolerance
        // detects stationary points (zero or non-zero residual) independently of lambda or learning_rate.
        const double grad_inf_norm = use_schur
            ? schur_solver_.gradient_inf_norm()
            : ((b_.size() > 0) ? b_.lpNorm<Eigen::Infinity>() : 0.0);
        if (!settings_.force_all_iterations && grad_inf_norm <= settings_.gradient_tolerance) {
            if (should_log()) {
                *log_stream_ << "[LM] Converged: gradient inf-norm (" << grad_inf_norm
                          << ") <= tolerance (" << settings_.gradient_tolerance << ")\n";
            }
            current_stats_.valid = true;
            current_stats_.status = OptimizerStatus::SUCCESS;
            current_stats_.delta_norm = 0.0;
            current_stats_.chi2 = 2.0 * current_cost;
            current_stats_.residual_norm = residual1_.norm();
            current_stats_.current_iteration++;
            return;
        }

        const auto& variables = graph_->get_all_variables();
        original_values_.resize(variables.size());
        for (size_t i = 0; i < variables.size(); ++i) {
            original_values_[i] = variables[i]->value();
        }

        // Cache undamped diagonal for scale-invariant Marquardt damping: H + lambda * diag(max(H_ii, 1e-6))
        Eigen::VectorXd damp_diag;
        if (!use_schur) {
            damp_diag.resize(H_.outerSize());
            for (int i = 0; i < H_.outerSize(); ++i) {
                damp_diag[i] = std::max(H_.coeff(i, i), MIN_MARQUARDT_DIAGONAL);
            }
        }

        double applied_lambda = 0.0;
        bool step_accepted = false;
        Eigen::VectorXd dx;
        double new_cost = current_cost;
        int lm_attempts = 0;
        const int max_lm_attempts = 10;

        // Levenberg-Marquardt loop: try different damping values until we get improvement
        while (!step_accepted && lm_attempts < max_lm_attempts) {
            if (stop_requested()) {
                break;
            }

            if (use_schur) {
                double min_diag = 0.0;
                double max_diag = 0.0;
                solve_stopwatch_.start();
                const SchurSolveStatus schur_status =
                    schur_solver_.solve(current_stats_.damping_parameter, dx, &min_diag, &max_diag, exec);
                solve_stopwatch_.stop();

                if (schur_status != SchurSolveStatus::SUCCESS) {
                    current_stats_.damping_parameter *= settings_.lambda_up_factor;
                    lm_attempts++;
                    if (should_log()) {
                        *log_stream_ << "[LM] Schur solve failed (min diag=" << min_diag
                                  << "), increasing lambda to " << current_stats_.damping_parameter << "\n";
                    }
                    continue;
                }
            } else {
                // Step 2: Update Marquardt diagonal damping: H = J^T J + λ * diag(max(H_ii, 1e-6))
                const double lambda_delta = current_stats_.damping_parameter - applied_lambda;
                if (lambda_delta != 0.0) {
                    for (int i = 0; i < H_.outerSize(); ++i) {
                        H_.coeffRef(i, i) += lambda_delta * damp_diag[i];
                    }
                    applied_lambda = current_stats_.damping_parameter;
                }

                // Step 3: Solve damped system
                solve_stopwatch_.start();
                solver_cache_.update(H_, graph_->structure_revision());
                if (solver_cache_.info() != Eigen::Success) {
                    solve_stopwatch_.stop();
                    // If factorization fails, increase damping and try again
                    current_stats_.damping_parameter *= settings_.lambda_up_factor;
                    lm_attempts++;
                    if (should_log()) {
                        *log_stream_ << "[LM] Factorization failed, increasing lambda to " << current_stats_.damping_parameter
                                  << "\n";
                    }
                    continue;
                }

                // Check for singular/ill-conditioned matrix via diagonal elements
                const HessianCondition condition = assess_hessian_condition(solver_cache_.vectorD());

                if (!condition.is_usable()) {
                    solve_stopwatch_.stop();
                    // Hessian is ill-conditioned, increase damping and try again
                    current_stats_.damping_parameter *= settings_.lambda_up_factor;
                    lm_attempts++;
                    if (should_log()) {
                        *log_stream_ << "[LM] Hessian is " << (condition.is_singular() ? "singular" : "ill-conditioned")
                                  << " (min diag=" << condition.min_diag
                                  << ", cond est=" << condition.condition_estimate()
                                  << "), increasing lambda to " << current_stats_.damping_parameter << "\n";
                    }
                    continue;
                }

                dx = solver_cache_.solve(b_);
                if (solver_cache_.info() != Eigen::Success) {
                    solve_stopwatch_.stop();
                    current_stats_.damping_parameter *= settings_.lambda_up_factor;
                    lm_attempts++;
                    if (should_log()) {
                        *log_stream_ << "[LM] Solve failed, increasing lambda to " << current_stats_.damping_parameter << "\n";
                    }
                    continue;
                }
                solve_stopwatch_.stop();
            }

            // Secondary stationary-point check on the unscaled, lightly damped LM step
            // (before learning_rate scaling). Catches high-weight optima where ||J^T r||_inf
            // stays above gradient_tolerance due to floating-point noise while ||dx|| is negligible.
            if (lm_attempts == 0 &&
                current_stats_.damping_parameter <= 1.0 &&
                !settings_.force_all_iterations &&
                dx.norm() < settings_.step_tolerance) {
                if (should_log()) {
                    *log_stream_ << "[LM] Converged at stationary point (||dx|| = " << dx.norm()
                              << " < " << settings_.step_tolerance << ")\n";
                }
                current_stats_.valid = true;
                current_stats_.status = OptimizerStatus::SUCCESS;
                current_stats_.delta_norm = dx.norm();
                current_stats_.chi2 = 2.0 * current_cost;
                current_stats_.residual_norm = residual1_.norm();
                current_stats_.current_iteration++;
                return;
            }

            dx *= settings_.learning_rate;

            // Step 4: Apply increment to variables (temporarily)
            update_vars_stopwatch_.start();
            graph_->apply_increment(dx);
            update_vars_stopwatch_.stop();

            // Step 5: Evaluate new cost
            residual_stopwatch_.start();
            graph_->compute_full_residual_vector(residual2_, exec);
            residual_stopwatch_.stop();
            new_cost = graph_->robust_cost();

            // Step 6: Check if step should be accepted
            if (new_cost < current_cost) {
                // Accept step: decrease damping for next iteration
                step_accepted = true;
                current_stats_.damping_parameter *= settings_.lambda_down_factor;
                current_stats_.damping_parameter = std::max(current_stats_.damping_parameter, 1e-12);

                if (should_log()) {
                    *log_stream_ << "[LM] Step accepted, cost: " << current_cost << " -> " << new_cost
                              << ", decreasing lambda to " << current_stats_.damping_parameter << "\n";
                }
            } else {
                // Reject step: restore original values and increase damping
                update_vars_stopwatch_.start();
                for (size_t i = 0; i < variables.size(); ++i) {
                    variables[i]->set_value_from_vector(original_values_[i]);
                }
                update_vars_stopwatch_.stop();

                current_stats_.damping_parameter *= settings_.lambda_up_factor;
                current_stats_.damping_parameter = std::min(current_stats_.damping_parameter, settings_.max_lambda);
                lm_attempts++;

                if (should_log()) {
                    *log_stream_ << "[LM] Step rejected, cost: " << current_cost << " -> " << new_cost
                              << ", increasing lambda to " << current_stats_.damping_parameter << "\n";
                }

                // If lambda becomes too large, we're stuck
                if (current_stats_.damping_parameter >= settings_.max_lambda) {
                    if (should_log()) {
                        *log_stream_ << "[LM] Lambda too large (" << current_stats_.damping_parameter
                                  << " >= " << settings_.max_lambda << "), stopping\n";
                    }
                    break;
                }
            }
        }

        // If no step was accepted, we're done (stopped, convergence, or failure)
        if (!step_accepted) {
            if (stop_requested()) {
                current_stats_.valid = true;
                current_stats_.status = OptimizerStatus::STOPPED;
                if (lm_attempts > 0) {
                    graph_->compute_full_residual_vector(residual1_);
                    residual1_valid_ = true;
                }
                if (should_log()) {
                    *log_stream_ << "[LM] Stopped early via stop_flag.\n";
                }
                return;
            }

            if (settings_.force_all_iterations) {
                // Keep running through max_num_iterations: reset damping so the next
                // iteration can attempt a fresh step instead of staying pinned at max_lambda.
                current_stats_.valid = true;
                current_stats_.status = OptimizerStatus::RUNNING;
                current_stats_.damping_parameter = settings_.initial_lambda;
            } else {
                double initial_cost = initial_stats_.chi2 * 0.5;
                if (current_cost < initial_cost) {
                    // cost has gone down since the beginning, so we will call this a win
                    current_stats_.valid = true;
                    current_stats_.status = OptimizerStatus::SUCCESS;

                } else {
                    current_stats_.valid = false;
                    current_stats_.status = (current_stats_.damping_parameter >= settings_.max_lambda)
                                                ? OptimizerStatus::ILL_CONDITIONED
                                                : OptimizerStatus::FAILED;
                }
            }

            if (should_log()) {
                *log_stream_ << "[LM] No acceptable step found after " << max_lm_attempts << " attempts\n";
            }
            // Set minimal step for convergence detection
            dx = Eigen::VectorXd::Zero(dx.size());
            new_cost = current_cost;

            // Refresh graph residual/cost caches so robust_cost() and quadratic_cost()
            // match the restored variables rather than the rejected trial step.
            graph_->compute_full_residual_vector(residual1_);
            residual1_valid_ = true;
        }

        // Step 7: Update statistics (use final accepted state)
        current_stats_.delta_norm = dx.norm();
        current_stats_.chi2 = 2.0 * new_cost;
        current_stats_.residual_norm = step_accepted ? residual2_.norm() : residual1_.norm();
        current_stats_.current_iteration++;

        // Step 8: Optional verbose logging
        if (should_log()) {
            const auto t_end = std::chrono::steady_clock::now();
            auto micros = [](auto duration) {
                return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
            };

            *log_stream_ << "\n[LM] Iteration " << current_stats_.current_iteration << " Summary:\n";
            *log_stream_ << "  Initial residual norm: " << residual1_.norm() << "\n";
            *log_stream_ << "  Final residual norm:   " << current_stats_.residual_norm << "\n";
            *log_stream_ << "  Step norm (||dx||):    " << current_stats_.delta_norm << "\n";
            *log_stream_ << "  chi²:                  " << current_stats_.chi2 << "\n";
            *log_stream_ << "  Damping (λ):           " << current_stats_.damping_parameter << "\n";
            *log_stream_ << "  LM attempts:           " << lm_attempts + 1 << "\n";
            *log_stream_ << "  Step accepted:         " << (step_accepted ? "YES" : "NO") << "\n";
            const double total_entries = static_cast<double>(J.rows()) * static_cast<double>(J.cols());
            const double density = (total_entries > 0.0) ? (100.0 * J.nonZeros() / total_entries) : 0.0;
            *log_stream_ << "  J: " << J.rows() << " x " << J.cols() << " | nnz = " << J.nonZeros()
                      << " | density = " << density << " %\n";
            *log_stream_ << "  Total time:            " << micros(t_end - t_start) << " us\n";
        }

        // residual2_ belongs to the accepted state, so it becomes the next step's starting residual
        if (step_accepted) {
            residual1_.swap(residual2_);
        }
    }

    void SparseOptimizer::prepare_to_estimate_covariances()
    {
        // Assume the graph has already been optimized - estimate the covariance of each variable

        if (cached_hessian_valid_for_covariance_est_) {
            // early end, if it was already valid
            return;
        }

        if (!optimization_complete_) {
            return;
        }

        const auto t_start = std::chrono::steady_clock::now();

        // Step 1: Evaluate the sparse Jacobian at the final converged state
        const Eigen::SparseMatrix<double>& J = graph_->compute_sparse_jacobian_matrix();

        // Step 2: compute Hessian
        cached_hessian_ = J.transpose() * J;

        solver_cache_.update(cached_hessian_, graph_->structure_revision());

        if (solver_cache_.info() != Eigen::Success) {
            if (should_log()) {
                *log_stream_ << "[SparseOptimizer] Sparse Cholesky factorization failed for covariance estimation.\n";
            }
            return;
        }

        // Check for singular/ill-conditioned matrix via diagonal elements
        const HessianCondition condition = assess_hessian_condition(solver_cache_.vectorD());

        if (!condition.is_usable()) {
            if (should_log()) {
                *log_stream_ << "[SparseOptimizer] Hessian is " << (condition.is_singular() ? "singular" : "ill-conditioned")
                          << " (min diag=" << condition.min_diag
                          << ", cond est=" << condition.condition_estimate()
                          << ") - covariance estimation may be unreliable.\n";
            }
            // Note: We still allow covariance estimation to proceed, but warn the user
        }

        compute_selected_inverse();
        cached_hessian_valid_for_covariance_est_ = true;

        if (should_log()) {

            const auto t_end = std::chrono::steady_clock::now();
            auto micros = [](auto duration) {
                return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
            };
            *log_stream_ << "estimate covariance" << std::endl;
            *log_stream_ << "  Total time:            " << micros(t_end - t_start) << " us\n";
        }
    }

    void SparseOptimizer::compute_selected_inverse()
    {
        selected_inverse_.clear();
        const int n = static_cast<int>(cached_hessian_.rows());
        if (n <= 0 || solver_cache_.info() != Eigen::Success) {
            return;
        }

        const Eigen::SparseMatrix<double> Ls = solver_cache_.matrixL();
        const Eigen::VectorXd D = solver_cache_.vectorD();
        const auto& perm_indices = solver_cache_.permutationP().indices();
        if (Ls.rows() != n || Ls.cols() != n || D.size() != n || perm_indices.size() != n) {
            return;
        }

        // Copy permutation mapping: unpermuted index r -> permuted index perm[r]
        selected_inverse_.n = n;
        selected_inverse_.perm.resize(static_cast<size_t>(n));
        for (int r = 0; r < n; ++r) {
            selected_inverse_.perm[static_cast<size_t>(r)] = perm_indices[r];
        }

        // Extract strict lower triangle of L into CSC (row > col, sorted ascending per column)
        selected_inverse_.outer.resize(static_cast<size_t>(n + 1), 0);
        const size_t est_nnz = static_cast<size_t>(std::max<Eigen::Index>(0, Ls.nonZeros() - n));
        selected_inverse_.rows.reserve(est_nnz);
        std::vector<double> l_vals;
        l_vals.reserve(est_nnz);

        for (int j = 0; j < n; ++j) {
            selected_inverse_.outer[static_cast<size_t>(j)] = static_cast<int>(selected_inverse_.rows.size());
            for (Eigen::SparseMatrix<double>::InnerIterator it(Ls, j); it; ++it) {
                const int r = static_cast<int>(it.row());
                if (r > j) {
                    selected_inverse_.rows.push_back(r);
                    l_vals.push_back(it.value());
                }
            }
        }
        selected_inverse_.outer[static_cast<size_t>(n)] = static_cast<int>(selected_inverse_.rows.size());

        selected_inverse_.values.assign(selected_inverse_.rows.size(), 0.0);
        selected_inverse_.diag.assign(static_cast<size_t>(n), 0.0);

        // Takahashi recursion: compute Z = (L D L^T)^-1 on the sparsity pattern of L, i = n-1 .. 0
        std::vector<double> z_col_scratch;
        for (int i = n - 1; i >= 0; --i) {
            const double di = D[i];
            if (!std::isfinite(di) || std::abs(di) < 1e-18) {
                selected_inverse_.clear();
                return;
            }

            const int start = selected_inverse_.outer[static_cast<size_t>(i)];
            const int end = selected_inverse_.outer[static_cast<size_t>(i + 1)];
            const int m = end - start;
            z_col_scratch.assign(static_cast<size_t>(m), 0.0);

            for (int a = 0; a < m; ++a) {
                const int col = selected_inverse_.rows[static_cast<size_t>(start + a)];
                const double l_a = l_vals[static_cast<size_t>(start + a)];
                z_col_scratch[static_cast<size_t>(a)] += l_a * selected_inverse_.diag[static_cast<size_t>(col)];

                int p_col = selected_inverse_.outer[static_cast<size_t>(col)];
                const int p_col_end = selected_inverse_.outer[static_cast<size_t>(col + 1)];
                for (int b = a + 1; b < m; ++b) {
                    const int row = selected_inverse_.rows[static_cast<size_t>(start + b)];
                    while (p_col < p_col_end && selected_inverse_.rows[static_cast<size_t>(p_col)] < row) {
                        ++p_col;
                    }
                    if (p_col < p_col_end && selected_inverse_.rows[static_cast<size_t>(p_col)] == row) {
                        const double z_rc = selected_inverse_.values[static_cast<size_t>(p_col)];
                        z_col_scratch[static_cast<size_t>(a)] += l_vals[static_cast<size_t>(start + b)] * z_rc;
                        z_col_scratch[static_cast<size_t>(b)] += l_a * z_rc;
                    }
                }
            }

            double diag_sum = 0.0;
            for (int a = 0; a < m; ++a) {
                const double z_ji = -z_col_scratch[static_cast<size_t>(a)];
                selected_inverse_.values[static_cast<size_t>(start + a)] = z_ji;
                diag_sum += l_vals[static_cast<size_t>(start + a)] * z_ji;
            }
            const double z_ii = (1.0 / di) - diag_sum;
            if (!std::isfinite(z_ii)) {
                selected_inverse_.clear();
                return;
            }
            selected_inverse_.diag[static_cast<size_t>(i)] = z_ii;
        }

        selected_inverse_.valid = true;
    }

    Eigen::MatrixXd SparseOptimizer::estimate_covariance(const std::shared_ptr<Variable>& variable, bool& covariance_valid)
    {
        covariance_valid = false;
        if (variable == nullptr) {
            if (should_log()) {
                *log_stream_ << "get covariance got an empty variable" << std::endl;
            }
            return Eigen::MatrixXd();
        }

        if (variable->is_constant() || variable->size() == 0) {
            if (should_log()) {
                *log_stream_ << "cannot get a covariance from a constant variable or one with no size" << std::endl;
            }
            return Eigen::MatrixXd();
        }

        if (!optimization_complete_) {
            if (should_log()) {
                *log_stream_ << "optimization was not complete prior to est" << std::endl;
            }
            return Eigen::MatrixXd();
        }

        if (!cached_hessian_valid_for_covariance_est_ || cached_hessian_.rows() == 0 || cached_hessian_.cols() == 0) {
            if (should_log()) {
                *log_stream_ << "cached hessian was invalid" << std::endl;
            }
            return Eigen::MatrixXd();
        }

        bool var_valid = false;
        const auto placement = graph_->variable_placement(variable->id(), var_valid);
        if (!var_valid) {
            if (should_log()) {
                *log_stream_ << "variable placement not found" << std::endl;
            }
            return Eigen::MatrixXd();
        }

        const int variable_size = placement.dim;
        Eigen::MatrixXd P(variable_size, variable_size);
        bool all_in_selected_inverse = selected_inverse_.valid;

        if (all_in_selected_inverse) {
            for (int r = 0; r < variable_size && all_in_selected_inverse; ++r) {
                const int qr = selected_inverse_.perm[static_cast<size_t>(placement.index + r)];
                P(r, r) = selected_inverse_.diag[static_cast<size_t>(qr)];
                for (int c = r + 1; c < variable_size; ++c) {
                    const int qc = selected_inverse_.perm[static_cast<size_t>(placement.index + c)];
                    double val = 0.0;
                    if (!selected_inverse_.lookup_permuted(qr, qc, val)) {
                        all_in_selected_inverse = false;
                        break;
                    }
                    P(r, c) = val;
                    P(c, r) = val;
                }
            }
        }

        if (!all_in_selected_inverse) {
            const int total_hessian_size = static_cast<int>(cached_hessian_.rows());
            Eigen::MatrixXd B = Eigen::MatrixXd::Zero(total_hessian_size, variable_size);
            for (int i = 0; i < variable_size; i++) {
                B(placement.index + i, i) = 1.0;
            }
            Eigen::MatrixXd X = solver_cache_.solve(B);
            if (solver_cache_.info() != Eigen::Success) {
                if (should_log()) {
                    *log_stream_ << "get covariance for variable " + variable->name() + ", solve failed" << std::endl;
                }
                return Eigen::MatrixXd();
            }
            P = X.block(placement.index, 0, variable_size, variable_size);
        }

        if (!P.allFinite()) {
            return Eigen::MatrixXd();
        }

        if (P.diagonal().maxCoeff() > 1e12) {
            return Eigen::MatrixXd();
        }

        covariance_valid = true;
        P = 0.5 * (P + P.transpose());
        return P;
    }

    Eigen::MatrixXd SparseOptimizer::estimate_covariance(const std::shared_ptr<Variable>& var_a, const std::shared_ptr<Variable>& var_b,
                                                         bool& covariance_valid)
    {
        if (var_a == var_b) {
            return estimate_covariance(var_a, covariance_valid);
        }

        covariance_valid = false;
        if (var_a == nullptr || var_b == nullptr) {
            return Eigen::MatrixXd();
        }
        if (var_a->is_constant() || var_a->size() == 0 || var_b->is_constant() || var_b->size() == 0) {
            return Eigen::MatrixXd();
        }
        if (!optimization_complete_ || !cached_hessian_valid_for_covariance_est_ ||
            cached_hessian_.rows() == 0 || cached_hessian_.cols() == 0) {
            return Eigen::MatrixXd();
        }

        bool valid_a = false, valid_b = false;
        const auto place_a = graph_->variable_placement(var_a->id(), valid_a);
        const auto place_b = graph_->variable_placement(var_b->id(), valid_b);
        if (!valid_a || !valid_b) {
            return Eigen::MatrixXd();
        }

        Eigen::MatrixXd P(place_a.dim, place_b.dim);
        bool all_in_selected_inverse = selected_inverse_.valid;

        if (all_in_selected_inverse) {
            for (int r = 0; r < place_a.dim && all_in_selected_inverse; ++r) {
                const int qr = selected_inverse_.perm[static_cast<size_t>(place_a.index + r)];
                for (int c = 0; c < place_b.dim; ++c) {
                    const int qc = selected_inverse_.perm[static_cast<size_t>(place_b.index + c)];
                    double val = 0.0;
                    if (!selected_inverse_.lookup_permuted(qr, qc, val)) {
                        all_in_selected_inverse = false;
                        break;
                    }
                    P(r, c) = val;
                }
            }
        }

        if (!all_in_selected_inverse) {
            const int total_hessian_size = static_cast<int>(cached_hessian_.rows());
            Eigen::MatrixXd B = Eigen::MatrixXd::Zero(total_hessian_size, place_b.dim);
            for (int i = 0; i < place_b.dim; ++i) {
                B(place_b.index + i, i) = 1.0;
            }
            Eigen::MatrixXd X = solver_cache_.solve(B);
            if (solver_cache_.info() != Eigen::Success) {
                return Eigen::MatrixXd();
            }
            P = X.block(place_a.index, 0, place_a.dim, place_b.dim);
        }

        if (!P.allFinite() || P.cwiseAbs().maxCoeff() > 1e12) {
            return Eigen::MatrixXd();
        }

        covariance_valid = true;
        return P;
    }

    void SparseOptimizer::print_all_covariances(std::ostream& os)
    {
        if (!cached_hessian_valid_for_covariance_est_) {
            prepare_to_estimate_covariances();
        }

        os << "\n\nPrinting out all covariances for the factor graph" << std::endl;

        for (auto var : graph_->get_all_variables()) {
            os << "variable: " + var->name() << std::endl;
            if (var->is_constant()) {
                os << "constant" << std::endl;
                continue;
            }
            bool cov_valid;
            auto cov = estimate_covariance(var, cov_valid);

            if (cov_valid) {
                os << cov << std::endl;
            } else {
                os << "invalid" << std::endl;
            }
        }
    }

} // namespace factorama