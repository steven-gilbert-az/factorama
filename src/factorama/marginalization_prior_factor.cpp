#include "factorama/marginalization_prior_factor.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace factorama
{

    MarginalizationPriorFactor::MarginalizationPriorFactor(
        int id,
        std::vector<std::shared_ptr<Variable>> boundary_variables,
        std::vector<std::shared_ptr<Variable>> linearization_points,
        Eigen::MatrixXd J_0,
        Eigen::VectorXd e_0)
        : boundary_variables_(std::move(boundary_variables))
        , linearization_points_(std::move(linearization_points))
        , J_0_(std::move(J_0))
        , e_0_(std::move(e_0))
    {
        id_ = id;

        if (boundary_variables_.empty()) {
            throw std::invalid_argument("MarginalizationPriorFactor: boundary_variables cannot be empty");
        }
        if (boundary_variables_.size() != linearization_points_.size()) {
            throw std::invalid_argument(
                "MarginalizationPriorFactor: boundary_variables and linearization_points sizes must match");
        }

        col_offsets_.reserve(boundary_variables_.size());
        total_boundary_dim_ = 0;
        for (size_t i = 0; i < boundary_variables_.size(); ++i) {
            if (boundary_variables_[i] == nullptr || linearization_points_[i] == nullptr) {
                throw std::invalid_argument("MarginalizationPriorFactor: null variable or linearization point");
            }
            if (boundary_variables_[i]->size() != linearization_points_[i]->size()) {
                throw std::invalid_argument(
                    "MarginalizationPriorFactor: variable size mismatch against linearization point");
            }
            col_offsets_.push_back(total_boundary_dim_);
            total_boundary_dim_ += boundary_variables_[i]->size();
        }

        if (J_0_.rows() == 0 || J_0_.cols() != total_boundary_dim_) {
            throw std::invalid_argument("MarginalizationPriorFactor: J_0 dimensions do not match boundary variables");
        }
        if (e_0_.size() != J_0_.rows()) {
            throw std::invalid_argument("MarginalizationPriorFactor: e_0 length must equal J_0.rows()");
        }
    }

    void MarginalizationPriorFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        Eigen::VectorXd dx(total_boundary_dim_);
        for (size_t i = 0; i < boundary_variables_.size(); ++i) {
            const int dim = boundary_variables_[i]->size();
            dx.segment(col_offsets_[i], dim) = boundary_variables_[i]->difference_from(*linearization_points_[i]);
        }
        result = J_0_ * dx + e_0_;
    }

    void MarginalizationPriorFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians_out) const
    {
        ensure_jacobian_count(jacobians_out, boundary_variables_.size());
        for (size_t i = 0; i < boundary_variables_.size(); ++i) {
            if (boundary_variables_[i]->is_constant()) {
                jacobians_out[i] = Eigen::MatrixXd();
            } else {
                const int dim = boundary_variables_[i]->size();
                jacobians_out[i] = J_0_.middleCols(col_offsets_[i], dim);
            }
        }
    }

    namespace detail
    {
        std::shared_ptr<MarginalizationPriorFactor> build_marginalization_prior(
            int factor_id,
            const std::vector<std::shared_ptr<Variable>>& elim_vars,
            const std::vector<std::shared_ptr<Variable>>& boundary_vars,
            const std::vector<std::shared_ptr<Factor>>& incident_factors,
            double rank_tolerance)
        {
            if (boundary_vars.empty() || incident_factors.empty()) {
                return nullptr;
            }
            if (!std::isfinite(rank_tolerance) || rank_tolerance < 0.0) {
                throw std::invalid_argument("marginalize_variables: rank_tolerance must be finite and >= 0");
            }

            // Assign local column offsets: [0 .. n_M-1] for eliminated active vars, [n_M .. n_M+n_B-1] for boundary vars
            std::unordered_map<int, int> var_offset;
            int n_M = 0;
            for (const auto& v : elim_vars) {
                if (v && !v->is_constant()) {
                    var_offset[v->id()] = n_M;
                    n_M += v->size();
                }
            }
            int n_B = 0;
            for (const auto& v : boundary_vars) {
                if (v && !v->is_constant()) {
                    var_offset[v->id()] = n_M + n_B;
                    n_B += v->size();
                }
            }

            if (n_B == 0) {
                return nullptr;
            }

            const int n_total = n_M + n_B;
            Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n_total, n_total);
            Eigen::VectorXd g = Eigen::VectorXd::Zero(n_total);

            std::vector<Eigen::MatrixXd> jac_list;
            bool contributed_any = false;

            for (const auto& factor : incident_factors) {
                if (!factor || !factor->is_enabled()) {
                    continue;
                }
                const int r_dim = factor->residual_size();
                if (r_dim <= 0) {
                    continue;
                }

                Eigen::VectorXd r = factor->compute_residual();
                factor->compute_jacobians(jac_list);

                double scale = 1.0;
                if (factor->kernel() != nullptr) {
                    scale = std::sqrt(factor->weight(r.squaredNorm()));
                    r *= scale;
                }

                const auto f_vars = factor->variables();
                // Collect active variable blocks for this factor
                struct BlockRef {
                    int offset;
                    int dim;
                    Eigen::MatrixXd J;
                };
                std::vector<BlockRef> blocks;
                blocks.reserve(f_vars.size());
                for (size_t i = 0; i < f_vars.size(); ++i) {
                    const auto& v = f_vars[i];
                    if (!v || v->is_constant()) {
                        continue;
                    }
                    auto it = var_offset.find(v->id());
                    if (it == var_offset.end()) {
                        continue;
                    }
                    if (i >= jac_list.size() || jac_list[i].size() == 0) {
                        continue;
                    }
                    blocks.push_back(BlockRef{
                        it->second,
                        v->size(),
                        (scale == 1.0) ? jac_list[i] : (scale * jac_list[i])
                    });
                }

                if (blocks.empty()) {
                    continue;
                }
                contributed_any = true;

                // Accumulate H += J^T J and g += J^T r block-by-block
                for (size_t a = 0; a < blocks.size(); ++a) {
                    g.segment(blocks[a].offset, blocks[a].dim).noalias() += blocks[a].J.transpose() * r;
                    for (size_t b = a; b < blocks.size(); ++b) {
                        const Eigen::MatrixXd H_ab = blocks[a].J.transpose() * blocks[b].J;
                        H.block(blocks[a].offset, blocks[b].offset, blocks[a].dim, blocks[b].dim).noalias() += H_ab;
                        if (a != b) {
                            H.block(blocks[b].offset, blocks[a].offset, blocks[b].dim, blocks[a].dim).noalias() +=
                                H_ab.transpose();
                        }
                    }
                }
            }

            if (!contributed_any) {
                return nullptr;
            }

            H = 0.5 * (H + H.transpose());

            // Schur complement: H_prior = H_BB - H_BM * H_MM^+ * H_MB, g_prior = g_B - H_BM * H_MM^+ * g_M
            Eigen::MatrixXd H_prior = H.bottomRightCorner(n_B, n_B);
            Eigen::VectorXd g_prior = g.tail(n_B);

            if (n_M > 0) {
                const Eigen::MatrixXd H_MM = H.topLeftCorner(n_M, n_M);
                const Eigen::MatrixXd H_MB = H.topRightCorner(n_M, n_B);
                const Eigen::VectorXd g_M = g.head(n_M);

                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_M(H_MM);
                if (es_M.info() != Eigen::Success) {
                    throw std::runtime_error("marginalize_variables: eigendecomposition of H_MM failed");
                }
                const Eigen::VectorXd& evals_M = es_M.eigenvalues();
                const Eigen::MatrixXd& evecs_M = es_M.eigenvectors();
                const double max_eval_M = std::max(0.0, evals_M.maxCoeff());
                const double cutoff_M = std::max(rank_tolerance, rank_tolerance * max_eval_M);

                Eigen::VectorXd inv_evals_M = Eigen::VectorXd::Zero(n_M);
                for (int i = 0; i < n_M; ++i) {
                    if (evals_M[i] > cutoff_M) {
                        inv_evals_M[i] = 1.0 / evals_M[i];
                    }
                }

                // H_MM^+ * H_MB and H_MM^+ * g_M via V * diag(inv) * V^T
                const Eigen::MatrixXd Vt_HMB = evecs_M.transpose() * H_MB;
                const Eigen::MatrixXd inv_Vt_HMB = inv_evals_M.asDiagonal() * Vt_HMB;
                H_prior.noalias() -= Vt_HMB.transpose() * inv_Vt_HMB;

                const Eigen::VectorXd Vt_gM = evecs_M.transpose() * g_M;
                g_prior.noalias() -= Vt_HMB.transpose() * (inv_evals_M.cwiseProduct(Vt_gM));
            }

            H_prior = 0.5 * (H_prior + H_prior.transpose());

            // Compress H_prior = U S U^T into compact square-root factor (J_0, e_0) keeping observable modes only
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_B(H_prior);
            if (es_B.info() != Eigen::Success) {
                throw std::runtime_error("marginalize_variables: eigendecomposition of H_prior failed");
            }
            const Eigen::VectorXd& evals_B = es_B.eigenvalues();
            const Eigen::MatrixXd& evecs_B = es_B.eigenvectors();
            const double max_eval_B = std::max(0.0, evals_B.maxCoeff());
            if (max_eval_B <= rank_tolerance) {
                return nullptr;
            }
            const double cutoff_B = std::max(rank_tolerance, rank_tolerance * max_eval_B);

            std::vector<int> kept_indices;
            kept_indices.reserve(static_cast<size_t>(n_B));
            for (int i = 0; i < n_B; ++i) {
                if (evals_B[i] > cutoff_B) {
                    kept_indices.push_back(i);
                }
            }
            if (kept_indices.empty()) {
                return nullptr;
            }

            const int k = static_cast<int>(kept_indices.size());
            Eigen::MatrixXd J_0(k, n_B);
            Eigen::VectorXd e_0(k);
            for (int row = 0; row < k; ++row) {
                const int idx = kept_indices[row];
                const double sqrt_s = std::sqrt(evals_B[idx]);
                const Eigen::VectorXd u = evecs_B.col(idx);
                J_0.row(row) = sqrt_s * u.transpose();
                e_0[row] = (u.dot(g_prior)) / sqrt_s;
            }

            // Snapshot boundary variables at current linearization point
            std::vector<std::shared_ptr<Variable>> lin_points;
            lin_points.reserve(boundary_vars.size());
            for (const auto& v : boundary_vars) {
                lin_points.push_back(v->clone());
            }

            return std::make_shared<MarginalizationPriorFactor>(
                factor_id, boundary_vars, std::move(lin_points), std::move(J_0), std::move(e_0));
        }
    } // namespace detail

} // namespace factorama
