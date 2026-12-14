#pragma once
#include <Eigen/Sparse>

namespace factorama
{
    /**
     * @brief Reusable solver state for the sparse normal equations
     *
     * Eigen's SimplicialLDLT works in two stages: working out the fill-reducing
     * ordering and symbolic factorization (analyzePattern), then the numeric
     * factorization (factorize). The first stage only depends on the sparsity
     * pattern, so SolverCache repeats it only when the graph structure changes.
     * If only variable values changed, the next solve only repeats factorize().
     *
     * @code
     * SolverCache cache;
     * cache.update(hessian, graph.structure_revision());
     * if (cache.info() == Eigen::Success) {
     *     Eigen::VectorXd dx = cache.solve(-gradient);
     * }
     * @endcode
     */
    class SolverCache
    {
    public:
        /**
         * @brief Throw away the analyzed pattern and factorization
         *
         * Call this when the solver is pointed at a different graph. The number
         * of pattern analyses seen so far is kept for diagnostics.
         */
        void invalidate();

        /**
         * @brief Analyze the pattern if needed, then factorize the matrix
         * @param normal_matrix Hessian of the normal equations
         * @param structure_revision Revision of the FactorGraph the matrix came from
         * @return Factorization status
         */
        Eigen::ComputationInfo update(const Eigen::SparseMatrix<double>& normal_matrix, int structure_revision);

        Eigen::ComputationInfo info() const { return solver_.info(); }

        Eigen::VectorXd solve(const Eigen::VectorXd& b) const { return solver_.solve(b); }
        Eigen::MatrixXd solve(const Eigen::MatrixXd& b) const { return solver_.solve(b); }

        /**
         * @brief Return the diagonal factor D from the cached LDL^T factorization
         *
         * Eigen's SimplicialLDLT factorizes the normal matrix H as P * H * P^T = L * D * L^T,
         * where D is the diagonal vector in the permuted ordering.
         * @return Vector of diagonal entries D_i in the permuted ordering
         */
        Eigen::VectorXd vectorD() const { return solver_.vectorD(); }

        /**
         * @brief Return the unit lower-triangular factor L from the cached LDL^T factorization
         *
         * Eigen's SimplicialLDLT factorizes the normal matrix H as P * H * P^T = L * D * L^T,
         * where L is a unit lower-triangular sparse matrix (1s on the diagonal) in the permuted ordering.
         * @return Unit lower-triangular sparse factor L
         */
        Eigen::SparseMatrix<double> matrixL() const { return solver_.matrixL(); }

        /**
         * @brief Return the fill-reducing permutation matrix P from the cached LDL^T factorization
         *
         * Eigen's SimplicialLDLT factorizes the normal matrix H as P * H * P^T = L * D * L^T,
         * where P is the fill-reducing permutation computed by analyzePattern(). For an unpermuted
         * index r of H, q = permutationP().indices()[r] gives the corresponding permuted index in L and D.
         * @return Fill-reducing permutation matrix P
         */
        const Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int>& permutationP() const
        {
            return solver_.permutationP();
        }

        int pattern_analysis_count() const { return pattern_analysis_count_; }

    private:
        bool pattern_matches(const Eigen::SparseMatrix<double>& normal_matrix, int structure_revision) const;

        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver_;

        bool pattern_analyzed_ = false;
        int analyzed_revision_ = -1;
        Eigen::Index analyzed_rows_ = 0;
        Eigen::Index analyzed_cols_ = 0;
        Eigen::Index analyzed_nonzeros_ = 0;
        int pattern_analysis_count_ = 0;
    };

} // namespace factorama
