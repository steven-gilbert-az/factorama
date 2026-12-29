#pragma once

#include <limits>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "factorama/factor_graph.hpp"
#include "factorama/parallel_executor.hpp"
#include "factorama/solver_cache.hpp"

namespace factorama
{
    enum class SchurSolveStatus
    {
        SUCCESS,
        SINGULAR,
        ILL_CONDITIONED,
        FAILED
    };

    /**
     * @brief Per-phase timing breakdown for a Schur-complement optimization run
     */
    struct SchurTimings
    {
        bool valid = false;
        double prepare_s = 0.0;
        double assemble_s = 0.0;
        double eliminate_s = 0.0;
        double reduced_solve_s = 0.0;
        double backsub_s = 0.0;
        int solve_calls = 0;
    };

    /**
     * @brief Schur-complement linear solver for bundle-adjustment / SLAM normal equations
     *
     * Partitions active variables into primary variables (e.g., poses) and an independent
     * set of eliminated variables (e.g., 3D landmarks / inverse-range landmarks that share
     * no factors with one another). Because the eliminated block H_ll is strictly
     * block-diagonal, the normal equations (H + lambda D) dx = b (with Marquardt
     * diagonal damping D = diag(max(H_ii, 1e-6))) can be reduced to the much smaller
     * primary system:
     *
     *   S = (H_pp + lambda D_p) - H_pl (H_ll + lambda D_l)^-1 H_pl^T
     *   g = b_p - H_pl (H_ll + lambda D_l)^-1 b_l
     *
     * Depending on the reduced system size and density, S is factorized via dense LDLT
     * (fast for small/dense covisibility graphs) or sparse SimplicialLDLT via SolverCache
     * (fast for large sparse graphs). Eliminated variables are recovered in O(L) via
     * back-substitution.
     */
    class SchurSolver
    {
    public:
        SchurSolver() = default;

        void invalidate();

        /**
         * @brief Analyze graph structure and precompute sparsity patterns if needed
         * @return true if the graph has an eliminable landmark partition; false to fall back to direct SparseLDLT
         */
        bool prepare_structure(const FactorGraph& graph, const Eigen::SparseMatrix<double>& J);

        /**
         * @brief Assemble H_pp, H_pl, H_ll, b_p, b_l directly from the sparse Jacobian and residual
         *
         * Call once per GN/LM iteration (reused across multiple LM damping retries).
         */
        void assemble(const Eigen::SparseMatrix<double>& J,
                      const Eigen::VectorXd& residual,
                      ParallelExecutor* executor = nullptr);

        /**
         * @brief Form and solve the damped Schur-complement system (H + lambda D) dx = b
         *
         * @param lambda Non-negative Marquardt LM damping parameter (0.0 for Gauss-Newton)
         * @param dx_out Output increment vector in the original GraphLayout variable ordering
         * @param min_diag_out Optional diagnostic output for minimum LDLT diagonal magnitude
         * @param max_diag_out Optional diagnostic output for maximum LDLT diagonal magnitude
         * @param executor Optional parallel executor for landmark elimination and back-substitution
         * @return Solve status (SUCCESS, SINGULAR, ILL_CONDITIONED, or FAILED)
         */
        SchurSolveStatus solve(double lambda,
                               Eigen::VectorXd& dx_out,
                               double* min_diag_out = nullptr,
                               double* max_diag_out = nullptr,
                               ParallelExecutor* executor = nullptr);

        /// Infinity-norm of the assembled right-hand side ||J^T r||_inf across all active variables.
        double gradient_inf_norm() const;

        bool can_use_schur() const { return can_use_schur_; }
        bool uses_dense_reduced_solver() const { return use_dense_reduced_; }
        int primary_dof() const { return primary_dof_; }
        int eliminated_dof() const { return eliminated_dof_; }
        int reduced_nnz() const { return reduced_nnz_; }
        const SolverCache& reduced_solver_cache() const { return reduced_solver_cache_; }

        void reset_timings() { timings_ = SchurTimings{}; }
        const SchurTimings& timings() const { return timings_; }

    private:
        using Mat63 = Eigen::Matrix<double, 6, 3>;
        using Mat66 = Eigen::Matrix<double, 6, 6>;
        using Mat36 = Eigen::Matrix<double, 3, 6>;
        using Vec6 = Eigen::Matrix<double, 6, 1>;

        struct PrimaryVarInfo
        {
            int orig_col = 0;
            int p_col = 0;
            int dim = 0;
        };

        struct EliminatedVarInfo
        {
            int orig_col = 0;
            int dim = 0;
            bool fast_6x3 = false; // true when dim == 3 and every incident primary has dim == 6

            std::vector<int> incident_primaries; // sorted unique primary indices
            std::vector<int> incident_p_cols;    // cached primary_vars_[p].p_col for fast_6x3 path

            // Precomputed lower-triangle S block indices for sparse reduced solver (pairs a >= b)
            std::vector<int> pair_s_block_indices;

            // Fixed-size storage for the common 3D landmark + 6-DOF pose case (fast_6x3 == true)
            Eigen::Matrix3d H_ll_3 = Eigen::Matrix3d::Zero();
            Eigen::Matrix3d C_inv_3 = Eigen::Matrix3d::Zero();
            Eigen::Vector3d b_l_3 = Eigen::Vector3d::Zero();
            std::vector<Mat63> E_6x3;

            // General dynamic-size storage (used when fast_6x3 == false)
            Eigen::MatrixXd H_ll;
            Eigen::MatrixXd C_inv;
            Eigen::VectorXd b_l;
            std::vector<Eigen::MatrixXd> E_blocks;
        };

        // Precomputed column offsets inside S_.valuePtr() for a (p_row, p_col) dense block
        struct SBlockOffsets
        {
            int p_row = 0;
            int p_col = 0;
            int rows = 0;
            int cols = 0;
            std::vector<int> col_val_base; // size == cols (populated when !use_dense_reduced_)
        };

        struct FactorPrimaryRef
        {
            int p_idx = 0;
            int p_col = 0;
            int dim = 0;
            int elim_slot = -1;
            std::vector<int> j_col_base; // offsets into J.valuePtr()
        };

        struct FactorPPPair
        {
            int a = 0; // index into FactorEntry::primaries (primaries[a].p_idx >= primaries[b].p_idx)
            int b = 0;
            int s_block_idx = -1;
        };

        struct FactorEntry
        {
            const Factor* factor = nullptr;
            int row_base = 0;
            int rows = 0;
            int elim_idx = -1;
            int elim_dim = 0;
            std::vector<int> elim_j_col_base;
            std::vector<FactorPrimaryRef> primaries;
            std::vector<FactorPPPair> pp_pairs;
        };

        // Flat packed entry for the common 3D bearing observation (3-res, 6-DOF pose, 3-DOF landmark)
        struct FastBearingEntry
        {
            const Factor* factor = nullptr;
            int row_base = 0;
            int p_idx = 0;
            int p_col = 0;
            int elim_idx = 0;
            int elim_slot = 0;
            int s_block_idx = -1;
            int j_p_col_base[6] = {};
            int j_l_col_base[3] = {};
        };

        // Per-worker scratch buffers so parallel assemble/eliminate need zero locks
        struct alignas(64) WorkerScratch
        {
            // Allocated only for worker_id >= 1 (worker 0 writes directly to main buffers)
            Eigen::MatrixXd dense_mat;
            std::vector<double> sparse_vals;
            Eigen::VectorXd vec_p;

            // L1-resident per-pose 6x6 diagonal H_pp accumulators for parallel bearing assembly
            std::vector<Mat66> H_pp_diag_6x6;

            std::vector<Mat63> W_6x3;
            std::vector<Eigen::MatrixXd> W_dyn;
            Eigen::MatrixXd mat_dyn;
            Eigen::VectorXd vec_dyn;

            double min_diag = std::numeric_limits<double>::max();
            double max_diag = 0.0;
            bool singular = false;
        };

        void ensure_worker_scratch(size_t num_workers);

        bool structure_valid_ = false;
        bool can_use_schur_ = false;
        bool use_dense_reduced_ = false;
        const FactorGraph* analyzed_graph_ = nullptr;
        int analyzed_revision_ = -1;

        int total_dof_ = 0;
        int primary_dof_ = 0;
        int eliminated_dof_ = 0;
        int reduced_nnz_ = 0;
        size_t max_incidences_ = 0;

        std::vector<PrimaryVarInfo> primary_vars_;
        std::vector<int> primary_diag_s_block_idx_;
        std::vector<EliminatedVarInfo> elim_vars_;
        std::vector<FastBearingEntry> fast_bearing_entries_; // grouped by elim_idx
        std::vector<int> lm_fast_bearing_offsets_;           // CSR offsets per landmark (size L + 1)
        std::vector<FactorEntry> factor_entries_;

        // Sparse reduced system buffers (used when !use_dense_reduced_)
        Eigen::SparseMatrix<double> S_;
        std::vector<double> H_pp_values_;
        std::vector<int> s_diag_val_idx_;
        std::vector<SBlockOffsets> s_blocks_;

        // Dense reduced system buffers (used when use_dense_reduced_)
        Eigen::MatrixXd H_pp_dense_;
        Eigen::MatrixXd S_dense_;
        Eigen::LDLT<Eigen::MatrixXd> dense_ldlt_;

        Eigen::VectorXd b_p_;
        Eigen::VectorXd g_s_;
        Eigen::VectorXd dx_p_;

        // Reusable scratch buffers
        std::vector<WorkerScratch> worker_scratch_;
        std::vector<Eigen::MatrixXd> J_p_scratch_;
        Eigen::MatrixXd J_l_scratch_;
        Eigen::MatrixXd mat_scratch_;

        SolverCache reduced_solver_cache_;
        SchurTimings timings_;
    };

} // namespace factorama
