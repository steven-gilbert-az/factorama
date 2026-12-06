#include "factorama/solver_cache.hpp"

namespace factorama
{
    void SolverCache::invalidate()
    {
        // analyzePattern() fully re-initializes the solver, so the object itself is kept
        pattern_analyzed_ = false;
        analyzed_revision_ = -1;
        analyzed_rows_ = 0;
        analyzed_cols_ = 0;
        analyzed_nonzeros_ = 0;
    }

    Eigen::ComputationInfo SolverCache::update(const Eigen::SparseMatrix<double>& normal_matrix,
                                               int structure_revision)
    {
        if (!pattern_matches(normal_matrix, structure_revision)) {
            solver_.analyzePattern(normal_matrix);
            pattern_analysis_count_++;

            if (solver_.info() != Eigen::Success) {
                pattern_analyzed_ = false;
                analyzed_revision_ = -1;
                return solver_.info();
            }

            pattern_analyzed_ = true;
            analyzed_revision_ = structure_revision;
            analyzed_rows_ = normal_matrix.rows();
            analyzed_cols_ = normal_matrix.cols();
            analyzed_nonzeros_ = normal_matrix.nonZeros();
        }

        solver_.factorize(normal_matrix);
        return solver_.info();
    }

    bool SolverCache::pattern_matches(const Eigen::SparseMatrix<double>& normal_matrix,
                                      int structure_revision) const
    {
        return pattern_analyzed_ && analyzed_revision_ == structure_revision &&
               analyzed_rows_ == normal_matrix.rows() && analyzed_cols_ == normal_matrix.cols() &&
               analyzed_nonzeros_ == normal_matrix.nonZeros();
    }

} // namespace factorama
