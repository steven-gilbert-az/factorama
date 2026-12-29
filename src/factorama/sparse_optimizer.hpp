#pragma once
#include <atomic>
#include <cstddef>

#include "factorama/factor_graph.hpp"
#include "factorama/parallel_executor.hpp"
#include "factorama/schur_solver.hpp"
#include "factorama/solver_cache.hpp"
#include "factorama/stopwatch.hpp"

namespace factorama
{

    /**
     * @brief Optimization algorithm selection
     */
    enum class OptimizerMethod
    {
        GaussNewton,       ///< Gauss-Newton method (faster, requires good initialization)
        LevenbergMarquardt ///< Levenberg-Marquardt method (more robust, handles poor initialization)
    };

    /**
     * @brief Linear solver strategy for normal equations
     */
    enum class LinearSolverType
    {
        SparseLDLT,      ///< Direct sparse LDLT factorization of the full normal equations
        SchurComplement  ///< Eliminate independent landmark blocks via Schur complement, then sparse LDLT
    };

    /**
     * @brief Optimization status codes
     */
    enum class OptimizerStatus
    {
        SUCCESS,          ///< Optimization completed successfully (converged or max iterations)
        RUNNING,          ///< Optimization is in progress
        SINGULAR_HESSIAN, ///< Hessian matrix is singular (not invertible)
        ILL_CONDITIONED,  ///< Hessian matrix is ill-conditioned (nearly singular)
        DIVERGED,         ///< Optimization diverged (residual growing)
        FAILED,           ///< Generic failure (e.g., factorization or solve failed)
        STOPPED           ///< Optimization stopped early via external stop_flag
    };

    /**
     * @brief Configuration settings for sparse optimization
     *
     * Controls convergence criteria, algorithm selection, and damping parameters.
     * See README.md for detailed usage examples.
     */
    struct OptimizerSettings
    {
        // Algorithm to use (GN or LM)
        OptimizerMethod method = OptimizerMethod::GaussNewton;

        // Linear solver strategy for the normal equations
        LinearSolverType linear_solver = LinearSolverType::SparseLDLT;

        // Maximum number of optimization iterations
        size_t max_num_iterations = 100;

        // Convergence threshold on the step norm (||dx||)
        double step_tolerance = 1e-6;

        // Convergence threshold on residual norm improvement
        double residual_tolerance = 1e-6;

        // Convergence threshold on gradient infinity-norm (||J^T r||_inf) for first-order stationarity
        double gradient_tolerance = 1e-10;

        // Initial damping parameter for LM
        double initial_lambda = 1e-3;

        // Maximum allowed lambda for LM (prevents runaway)
        double max_lambda = 1e5;

        // Damping adjustment multiplier
        double lambda_up_factor = 10.0;
        double lambda_down_factor = 0.1;

        // Optional learning rate (for GN) — 1.0 = full step
        double learning_rate = 1.0;

        // Enable verbose logging
        bool verbose = false;

        // Enable rank deficiency check (may cost extra time)
        bool check_rank_deficiency = false;

        // Run all max_num_iterations steps without stopping early on convergence or divergence.
        // Hard solver failures (singular Hessian, failed factorization) still stop the run.
        bool force_all_iterations = false;

        // Optional external cancellation flag checked before each iteration and LM retry.
        // Non-owning: when non-null, the pointed-to atomic must outlive optimize().
        const std::atomic<bool>* stop_flag = nullptr;

        // Simple multithreading mode: worker count owned lazily by SparseOptimizer.
        // 1 = single-threaded (default), 0 = auto (hardware_concurrency). Ignored when executor != nullptr.
        int num_threads = 1;

        // Advanced multithreading mode: optional non-owning external executor (e.g., ThreadPoolExecutor
        // pinned to specific CPU cores or shared across optimizers). Overrides num_threads when non-null.
        ParallelExecutor* executor = nullptr;
    };

    /**
     * @brief Runtime statistics from optimization iterations
     *
     * Tracks convergence metrics and algorithm state during optimization.
     */
    struct OptimizerStats
    {
        bool valid = false;                                ///< Whether these statistics are valid
        OptimizerStatus status = OptimizerStatus::RUNNING; ///< Current optimization status
        double chi2 = -1.0;                                ///< Chi-squared cost (||residual||^2)
        double delta_norm = -1.0;                          ///< Norm of optimization step
        double residual_norm = -1.0;                       ///< Norm of residual vector
        int current_iteration = 0;                         ///< Current iteration number
        int rank = -1;                                     ///< Matrix rank (if computed)

        double damping_parameter = 1e-3; ///< Levenberg-Marquardt damping parameter (lambda)
    };

    /**
     * @brief Wall-clock timing breakdown (seconds) from the most recent optimize() call
     */
    struct OptimizerTimings
    {
        double total_s = 0.0;
        double residual_s = 0.0;
        double jacobian_s = 0.0;
        double hessian_s = 0.0;
        double solve_s = 0.0;
        double update_vars_s = 0.0;
        SchurTimings schur;
    };

    /**
     * @brief Sparse non-linear least squares optimizer
     *
     * Implements Gauss-Newton and Levenberg-Marquardt algorithms using Eigen's sparse
     * linear algebra. Designed to work with FactorGraph for bundle adjustment and SLAM problems.
     *
     * @code
     * SparseOptimizer optimizer;
     * OptimizerSettings settings;
     * settings.method = OptimizerMethod::LevenbergMarquardt;
     * optimizer.setup(graph_ptr, settings);
     * optimizer.optimize();
     * @endcode
     */
    class SparseOptimizer
    {
    public:
        SparseOptimizer() = default;

        /**
         * @brief Configure optimizer with factor graph and settings
         * @param graph_ptr Shared pointer to finalized FactorGraph
         * @param settings Optimization configuration (algorithm, tolerances, etc.)
         */
        void setup(std::shared_ptr<FactorGraph> graph_ptr, const OptimizerSettings& settings);

        /**
         * @brief Run optimization until convergence or max iterations
         * Updates variable values in the associated FactorGraph
         */
        void optimize();

        /**
         * @brief Compute and cache Hessian for covariance estimation
         */
        void prepare_to_estimate_covariances();

        /**
         * @brief Estimate covariance matrix for a specific variable
         * @param variable Variable to compute covariance for
         * @param valid_out Set to true if computation succeeded
         * @return Covariance matrix (empty if invalid)
         */
        Eigen::MatrixXd estimate_covariance(const std::shared_ptr<Variable>& variable, bool& valid_out);

        /**
         * @brief Estimate cross-covariance block Cov(var_a, var_b) between two variables
         * @param var_a Row variable (dim_a)
         * @param var_b Column variable (dim_b)
         * @param valid_out Set to true if computation succeeded
         * @return Cross-covariance matrix of shape (dim_a x dim_b), or empty if invalid
         */
        Eigen::MatrixXd estimate_covariance(const std::shared_ptr<Variable>& var_a, const std::shared_ptr<Variable>& var_b, bool& valid_out);

        /**
         * @brief Print covariance matrices for all variables in the graph
         */
        void print_all_covariances(std::ostream& os = std::cout);

        /**
         * @brief Set output stream for verbose optimizer logs (nullptr disables logging)
         */
        void set_logger(std::ostream *log_stream) { log_stream_ = log_stream; }
        std::ostream *logger() const { return log_stream_; }

        /**
         * @brief Get current optimizer settings
         * @return Reference to optimization settings
         */
        const OptimizerSettings& settings() const { return settings_; }

        /**
         * @brief Get the reusable solver state
         *
         * The solver only repeats its pattern analysis when the graph structure changes.
         */
        const SolverCache& solver_cache() const { return solver_cache_; }

        /**
         * @brief Get timing breakdown from the most recent optimize() call
         */
        const OptimizerTimings& timings() const { return timings_; }

        OptimizerStats initial_stats_;
        OptimizerStats current_stats_;

    private:
        bool should_log() const { return settings_.verbose && log_stream_ != nullptr; }
        bool stop_requested() const
        {
            return settings_.stop_flag != nullptr && settings_.stop_flag->load(std::memory_order_relaxed);
        }
        ParallelExecutor* active_executor();
        std::ostream *log_stream_ = &std::cout;

        // ---- Core Settings and Graph ----
        OptimizerSettings settings_;
        std::shared_ptr<FactorGraph> graph_;

        bool optimization_complete_ = false;

        // Selected inverse Z = (L D L^T)^-1 = P * H^-1 * P^T on the sparsity pattern of L
        // Computed once in prepare_to_estimate_covariances() via Takahashi recursion.
        struct SelectedInverse
        {
            bool valid = false;
            int n = 0;
            std::vector<int> perm;      // unpermuted index -> permuted index: q = perm[idx]
            std::vector<int> outer;     // CSC column pointers (size n + 1) for strict lower L
            std::vector<int> rows;      // sorted strict lower row indices (row > col)
            std::vector<double> values; // Z(row, col) matching rows[]
            std::vector<double> diag;   // Z(i, i) for i in [0, n)

            void clear()
            {
                valid = false;
                n = 0;
                perm.clear();
                outer.clear();
                rows.clear();
                values.clear();
                diag.clear();
            }

            bool lookup_permuted(int r, int c, double& out) const
            {
                if (r == c) {
                    out = diag[r];
                    return true;
                }
                if (r < c) {
                    std::swap(r, c);
                }
                const int begin = outer[c];
                const int end = outer[c + 1];
                const auto it = std::lower_bound(rows.begin() + begin, rows.begin() + end, r);
                if (it != rows.begin() + end && *it == r) {
                    out = values[static_cast<size_t>(it - rows.begin())];
                    return true;
                }
                return false;
            }
        };

        void compute_selected_inverse();

        // Cached Hessian & Takahashi selected inverse (for covariance estimates)
        bool cached_hessian_valid_for_covariance_est_ = false;
        Eigen::SparseMatrix<double> cached_hessian_;
        SelectedInverse selected_inverse_;

        // Cached Residuals
        Eigen::VectorXd residual1_;
        Eigen::VectorXd residual2_;
        // True when residual1_ matches the current variable values. Lets consecutive steps
        // reuse the residual computed at the end of the previous step.
        bool residual1_valid_ = false;
        // Reused storage for the values LM restores when a step is rejected
        std::vector<Eigen::VectorXd> original_values_;
        Eigen::SparseMatrix<double> H_;
        Eigen::VectorXd b_;


        // Reusable solver state: pattern analysis and factorization
        SolverCache solver_cache_;
        SchurSolver schur_solver_;
        std::unique_ptr<ThreadPoolExecutor> owned_executor_;
        size_t owned_executor_threads_ = 1;

        // ---- Optimization Step Functions ----
        void single_step_gauss_newton();
        void single_step_levenberg_marquardt();

        // Stopwatches and finalized timing breakdown from the last optimize() call
        Stopwatch residual_stopwatch_;
        Stopwatch jacobian_stopwatch_;
        Stopwatch hessian_stopwatch_;
        Stopwatch solve_stopwatch_;
        Stopwatch update_vars_stopwatch_;
        OptimizerTimings timings_;
    };

} // namespace factorama