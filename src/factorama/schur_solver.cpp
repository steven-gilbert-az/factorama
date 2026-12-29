#include "factorama/schur_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace factorama
{
    namespace
    {
        constexpr double kMinHessianDiagonal = 1e-14;
        constexpr double kMaxConditionEstimate = 1e12;
        constexpr double kMinMarquardtDiagonal = 1e-6;

        // Use dense LDLT for the reduced primary system when small/moderately dense;
        // switch to sparse SimplicialLDLT for large sparse pose graphs (e.g. long corridors).
        constexpr int kDenseMaxPrimaryDof = 600;
        constexpr int kDenseAlwaysPrimaryDof = 180;
        constexpr double kDenseDensityThreshold = 0.20;

        // Avoid waking worker threads when landmark count is too small to amortize barrier cost
        constexpr size_t kMinLandmarksForParallel = 400;

        bool is_eliminable_candidate(const Variable& var)
        {
            const auto type = var.type();
            return type == VariableType::position || type == VariableType::inverse_range_landmark;
        }

        uint64_t pack_pair(int p_row, int p_col)
        {
            return (static_cast<uint64_t>(static_cast<uint32_t>(p_row)) << 32) |
                   static_cast<uint64_t>(static_cast<uint32_t>(p_col));
        }

        std::vector<int> find_j_col_bases(const Eigen::SparseMatrix<double>& J,
                                          int row_base,
                                          int rows,
                                          int col_base,
                                          int cols)
        {
            std::vector<int> bases(static_cast<size_t>(cols), -1);
            if (rows == 0 || cols == 0) {
                return bases;
            }
            const int* outer = J.outerIndexPtr();
            const int* inner = J.innerIndexPtr();
            for (int c = 0; c < cols; ++c) {
                const int col = col_base + c;
                const int col_begin = outer[col];
                const int col_end = outer[col + 1];
                const int* first = std::lower_bound(inner + col_begin, inner + col_end, row_base);
                if (first + rows > inner + col_end || *first != row_base) {
                    throw std::runtime_error("SchurSolver: sparse Jacobian pattern missing expected block");
                }
                bases[static_cast<size_t>(c)] = static_cast<int>(first - inner);
            }
            return bases;
        }

        void load_j_block(const double* j_vals,
                          const std::vector<int>& col_bases,
                          int rows,
                          Eigen::MatrixXd& out)
        {
            const int cols = static_cast<int>(col_bases.size());
            out.resize(rows, cols);
            for (int c = 0; c < cols; ++c) {
                std::memcpy(out.col(c).data(), j_vals + col_bases[static_cast<size_t>(c)],
                            static_cast<size_t>(rows) * sizeof(double));
            }
        }

        // Fast closed-form symmetric 3x3 LDL^T inverse with conditioning tracking
        inline bool invert_spd_3x3(const Eigen::Matrix3d& C,
                                   Eigen::Matrix3d& C_inv,
                                   double& min_diag,
                                   double& max_diag)
        {
            const double c00 = C(0, 0);
            const double c10 = C(1, 0);
            const double c11 = C(1, 1);
            const double c20 = C(2, 0);
            const double c21 = C(2, 1);
            const double c22 = C(2, 2);

            const double d0 = c00;
            if (!std::isfinite(d0) || d0 < kMinHessianDiagonal) {
                return false;
            }
            const double inv_d0 = 1.0 / d0;
            const double l10 = c10 * inv_d0;
            const double l20 = c20 * inv_d0;

            const double d1 = c11 - l10 * c10;
            if (!std::isfinite(d1) || d1 < kMinHessianDiagonal) {
                return false;
            }
            const double inv_d1 = 1.0 / d1;
            const double t21 = c21 - l20 * c10;
            const double l21 = t21 * inv_d1;

            const double d2 = c22 - l20 * c20 - l21 * t21;
            if (!std::isfinite(d2) || d2 < kMinHessianDiagonal) {
                return false;
            }
            const double inv_d2 = 1.0 / d2;

            min_diag = std::min({min_diag, d0, d1, d2});
            max_diag = std::max({max_diag, d0, d1, d2});

            const double il10 = -l10;
            const double il21 = -l21;
            const double il20 = l10 * l21 - l20;

            const double s00 = inv_d0 + il10 * il10 * inv_d1 + il20 * il20 * inv_d2;
            const double s10 = il10 * inv_d1 + il20 * il21 * inv_d2;
            const double s20 = il20 * inv_d2;
            const double s11 = inv_d1 + il21 * il21 * inv_d2;
            const double s21 = il21 * inv_d2;
            const double s22 = inv_d2;

            C_inv(0, 0) = s00;
            C_inv(1, 0) = s10;
            C_inv(0, 1) = s10;
            C_inv(2, 0) = s20;
            C_inv(0, 2) = s20;
            C_inv(1, 1) = s11;
            C_inv(2, 1) = s21;
            C_inv(1, 2) = s21;
            C_inv(2, 2) = s22;
            return true;
        }

        // General symmetric positive-definite block inverse for arbitrary dimension
        bool invert_spd_block(const Eigen::MatrixXd& C,
                              Eigen::MatrixXd& C_inv,
                              double& min_diag,
                              double& max_diag)
        {
            const int d = static_cast<int>(C.rows());
            if (d == 1) {
                const double v = C(0, 0);
                if (!std::isfinite(v) || v < kMinHessianDiagonal) {
                    return false;
                }
                min_diag = std::min(min_diag, v);
                max_diag = std::max(max_diag, v);
                C_inv.resize(1, 1);
                C_inv(0, 0) = 1.0 / v;
                return true;
            }

            if (d == 3) {
                Eigen::Matrix3d C3 = C;
                Eigen::Matrix3d C3_inv;
                if (!invert_spd_3x3(C3, C3_inv, min_diag, max_diag)) {
                    return false;
                }
                C_inv = C3_inv;
                return true;
            }

            Eigen::LDLT<Eigen::MatrixXd> ldlt(C);
            if (ldlt.info() != Eigen::Success) {
                return false;
            }
            const Eigen::VectorXd diag = ldlt.vectorD();
            if (!diag.allFinite() || diag.minCoeff() < kMinHessianDiagonal) {
                return false;
            }
            min_diag = std::min(min_diag, diag.minCoeff());
            max_diag = std::max(max_diag, diag.maxCoeff());
            C_inv = ldlt.solve(Eigen::MatrixXd::Identity(d, d));
            return C_inv.allFinite();
        }
    } // namespace

    void SchurSolver::invalidate()
    {
        structure_valid_ = false;
        can_use_schur_ = false;
        use_dense_reduced_ = false;
        analyzed_graph_ = nullptr;
        analyzed_revision_ = -1;
        total_dof_ = 0;
        primary_dof_ = 0;
        eliminated_dof_ = 0;
        reduced_nnz_ = 0;
        max_incidences_ = 0;
        primary_vars_.clear();
        primary_diag_s_block_idx_.clear();
        elim_vars_.clear();
        fast_bearing_entries_.clear();
        lm_fast_bearing_offsets_.clear();
        factor_entries_.clear();
        worker_scratch_.clear();
        S_.resize(0, 0);
        H_pp_values_.clear();
        s_diag_val_idx_.clear();
        s_blocks_.clear();
        H_pp_dense_.resize(0, 0);
        S_dense_.resize(0, 0);
        reduced_solver_cache_.invalidate();
    }

    bool SchurSolver::prepare_structure(const FactorGraph& graph, const Eigen::SparseMatrix<double>& J)
    {
        const int rev = graph.structure_revision();
        if (structure_valid_ && analyzed_graph_ == &graph && analyzed_revision_ == rev) {
            return can_use_schur_;
        }

        const auto t_prep0 = std::chrono::steady_clock::now();
        invalidate();
        analyzed_graph_ = &graph;
        analyzed_revision_ = rev;
        structure_valid_ = true;

        const auto& layout = graph.layout();
        const auto& variables = graph.get_all_variables();
        const auto& factors = graph.get_all_factors();
        total_dof_ = layout.num_values();

        // Step 1: Identify candidate eliminable variables (active landmarks / inverse-range landmarks)
        std::unordered_set<int> candidate_ids;
        for (const auto& var : variables) {
            if (!var || var->is_constant() || var->size() <= 0) {
                continue;
            }
            if (is_eliminable_candidate(*var)) {
                candidate_ids.insert(var->id());
            }
        }

        if (candidate_ids.empty()) {
            can_use_schur_ = false;
            return false;
        }

        // Step 2: Guarantee strict independence of eliminated variables.
        // If any factor connects >= 2 candidates, demote those candidates to primary.
        for (const auto& factor : factors) {
            if (!factor) {
                continue;
            }
            bool ok = false;
            const FactorPlacement fp = layout.factor_placement(factor->id(), ok);
            if (!ok) {
                continue;
            }
            std::vector<int> touched_candidates;
            for (Variable* v : fp.active_variables) {
                if (candidate_ids.count(v->id()) > 0) {
                    touched_candidates.push_back(v->id());
                }
            }
            if (touched_candidates.size() >= 2) {
                for (int cid : touched_candidates) {
                    candidate_ids.erase(cid);
                }
            }
        }

        if (candidate_ids.empty()) {
            can_use_schur_ = false;
            return false;
        }

        // Step 3: Partition active variables into Primary (P) and Eliminated (L)
        std::unordered_map<int, int> var_id_to_p_idx;
        std::unordered_map<int, int> var_id_to_l_idx;

        primary_dof_ = 0;
        eliminated_dof_ = 0;
        for (const auto& var : variables) {
            if (!var || var->is_constant() || var->size() <= 0) {
                continue;
            }
            bool ok = false;
            const VariablePlacement vp = layout.variable_placement(var->id(), ok);
            if (!ok || vp.dim <= 0) {
                continue;
            }

            if (candidate_ids.count(var->id()) > 0) {
                const int l_idx = static_cast<int>(elim_vars_.size());
                EliminatedVarInfo info;
                info.orig_col = vp.index;
                info.dim = vp.dim;
                elim_vars_.push_back(std::move(info));
                var_id_to_l_idx[var->id()] = l_idx;
                eliminated_dof_ += vp.dim;
            } else {
                const int p_idx = static_cast<int>(primary_vars_.size());
                PrimaryVarInfo info;
                info.orig_col = vp.index;
                info.p_col = primary_dof_;
                info.dim = vp.dim;
                primary_vars_.push_back(info);
                var_id_to_p_idx[var->id()] = p_idx;
                primary_dof_ += vp.dim;
            }
        }

        if (primary_vars_.empty() || elim_vars_.empty()) {
            can_use_schur_ = false;
            return false;
        }

        // Step 4: Collect factor entries, landmark incidences, and reduced-system block sparsity
        std::unordered_map<uint64_t, int> pair_to_s_block_idx;
        auto register_s_block = [&](int p_a, int p_b) -> int {
            const int p_row = std::max(p_a, p_b);
            const int p_col = std::min(p_a, p_b);
            const uint64_t key = pack_pair(p_row, p_col);
            auto it = pair_to_s_block_idx.find(key);
            if (it != pair_to_s_block_idx.end()) {
                return it->second;
            }
            const int idx = static_cast<int>(s_blocks_.size());
            SBlockOffsets blk;
            blk.p_row = p_row;
            blk.p_col = p_col;
            blk.rows = primary_vars_[static_cast<size_t>(p_row)].dim;
            blk.cols = primary_vars_[static_cast<size_t>(p_col)].dim;
            s_blocks_.push_back(std::move(blk));
            pair_to_s_block_idx[key] = idx;
            return idx;
        };

        // Ensure every primary diagonal block exists in S_ (needed for LM damping +lambda*I)
        primary_diag_s_block_idx_.resize(primary_vars_.size());
        for (int p = 0; p < static_cast<int>(primary_vars_.size()); ++p) {
            primary_diag_s_block_idx_[static_cast<size_t>(p)] = register_s_block(p, p);
        }

        factor_entries_.reserve(factors.size());
        size_t max_factor_primaries = 0;
        for (const auto& factor : factors) {
            if (!factor) {
                continue;
            }
            bool ok = false;
            const FactorPlacement fp = layout.factor_placement(factor->id(), ok);
            if (!ok || fp.residual_dim == 0 || fp.active_variables.empty()) {
                continue;
            }

            FactorEntry entry;
            entry.factor = factor.get();
            entry.row_base = fp.residual_index;
            entry.rows = fp.residual_dim;

            for (size_t i = 0; i < fp.active_variables.size(); ++i) {
                const int vid = fp.active_variables[i]->id();
                const int col_base = fp.variable_column_indices[i];
                const int dim = fp.variable_dims[i];

                auto l_it = var_id_to_l_idx.find(vid);
                if (l_it != var_id_to_l_idx.end()) {
                    entry.elim_idx = l_it->second;
                    entry.elim_dim = dim;
                    entry.elim_j_col_base = find_j_col_bases(J, entry.row_base, entry.rows, col_base, dim);
                } else {
                    const int p_idx = var_id_to_p_idx.at(vid);
                    FactorPrimaryRef pref;
                    pref.p_idx = p_idx;
                    pref.p_col = primary_vars_[static_cast<size_t>(p_idx)].p_col;
                    pref.dim = dim;
                    pref.j_col_base = find_j_col_bases(J, entry.row_base, entry.rows, col_base, dim);
                    entry.primaries.push_back(std::move(pref));
                }
            }

            max_factor_primaries = std::max(max_factor_primaries, entry.primaries.size());

            // Record primary-primary pairs for H_pp
            for (size_t i = 0; i < entry.primaries.size(); ++i) {
                for (size_t j = 0; j <= i; ++j) {
                    const int p_i = entry.primaries[i].p_idx;
                    const int p_j = entry.primaries[j].p_idx;
                    FactorPPPair pp;
                    if (p_i >= p_j) {
                        pp.a = static_cast<int>(i);
                        pp.b = static_cast<int>(j);
                    } else {
                        pp.a = static_cast<int>(j);
                        pp.b = static_cast<int>(i);
                    }
                    pp.s_block_idx = register_s_block(p_i, p_j);
                    entry.pp_pairs.push_back(pp);
                }
            }

            // Record landmark-primary incidences
            if (entry.elim_idx >= 0) {
                auto& lm = elim_vars_[static_cast<size_t>(entry.elim_idx)];
                for (const auto& pref : entry.primaries) {
                    lm.incident_primaries.push_back(pref.p_idx);
                }
            }

            factor_entries_.push_back(std::move(entry));
        }

        // Deduplicate & sort each landmark's incident primaries, register Schur fill-in blocks,
        // and detect whether each landmark qualifies for the fixed-size (6x3) fast path.
        size_t max_incidences = 0;
        for (auto& lm : elim_vars_) {
            std::sort(lm.incident_primaries.begin(), lm.incident_primaries.end());
            lm.incident_primaries.erase(
                std::unique(lm.incident_primaries.begin(), lm.incident_primaries.end()),
                lm.incident_primaries.end());

            const size_t k = lm.incident_primaries.size();
            max_incidences = std::max(max_incidences, k);

            bool all_p_dim_6 = (lm.dim == 3);
            lm.incident_p_cols.resize(k);
            for (size_t a = 0; a < k; ++a) {
                const auto& p_info = primary_vars_[static_cast<size_t>(lm.incident_primaries[a])];
                lm.incident_p_cols[a] = p_info.p_col;
                if (p_info.dim != 6) {
                    all_p_dim_6 = false;
                }
            }
            lm.fast_6x3 = all_p_dim_6;

            if (lm.fast_6x3) {
                lm.E_6x3.resize(k);
            } else {
                lm.H_ll.resize(lm.dim, lm.dim);
                lm.C_inv.resize(lm.dim, lm.dim);
                lm.b_l.resize(lm.dim);
                lm.E_blocks.resize(k);
                for (size_t a = 0; a < k; ++a) {
                    const int p_dim = primary_vars_[static_cast<size_t>(lm.incident_primaries[a])].dim;
                    lm.E_blocks[a].resize(p_dim, lm.dim);
                }
            }

            lm.pair_s_block_indices.reserve(k * (k + 1) / 2);
            for (size_t a = 0; a < k; ++a) {
                const int p_row = lm.incident_primaries[a];
                for (size_t b = 0; b <= a; ++b) {
                    const int p_col = lm.incident_primaries[b];
                    lm.pair_s_block_indices.push_back(register_s_block(p_row, p_col));
                }
            }
        }

        // Bind each factor's primary refs to its landmark's E slot, and split out fast bearing factors
        // into a flat contiguous array for cache-friendly assembly.
        std::vector<FactorEntry> general_entries;
        general_entries.reserve(factor_entries_.size());
        fast_bearing_entries_.reserve(factor_entries_.size());

        for (auto& entry : factor_entries_) {
            if (entry.elim_idx >= 0) {
                const auto& lm = elim_vars_[static_cast<size_t>(entry.elim_idx)];
                const auto& inc = lm.incident_primaries;
                for (auto& pref : entry.primaries) {
                    auto it = std::lower_bound(inc.begin(), inc.end(), pref.p_idx);
                    pref.elim_slot = static_cast<int>(it - inc.begin());
                }
                if (entry.rows == 3 && entry.primaries.size() == 1 && entry.primaries[0].dim == 6 &&
                    entry.elim_dim == 3 && lm.fast_6x3) {
                    FastBearingEntry fb;
                    fb.factor = entry.factor;
                    fb.row_base = entry.row_base;
                    fb.p_idx = entry.primaries[0].p_idx;
                    fb.p_col = entry.primaries[0].p_col;
                    fb.elim_idx = entry.elim_idx;
                    fb.elim_slot = entry.primaries[0].elim_slot;
                    fb.s_block_idx = entry.pp_pairs[0].s_block_idx;
                    for (int c = 0; c < 6; ++c) {
                        fb.j_p_col_base[c] = entry.primaries[0].j_col_base[static_cast<size_t>(c)];
                    }
                    for (int c = 0; c < 3; ++c) {
                        fb.j_l_col_base[c] = entry.elim_j_col_base[static_cast<size_t>(c)];
                    }
                    fast_bearing_entries_.push_back(fb);
                    continue;
                }
            }
            general_entries.push_back(std::move(entry));
        }
        factor_entries_ = std::move(general_entries);

        // Group fast bearing entries by landmark so parallel assembly owns disjoint landmarks
        std::sort(fast_bearing_entries_.begin(), fast_bearing_entries_.end(),
                  [](const FastBearingEntry& a, const FastBearingEntry& b) {
                      if (a.elim_idx != b.elim_idx) {
                          return a.elim_idx < b.elim_idx;
                      }
                      return a.p_idx < b.p_idx;
                  });

        lm_fast_bearing_offsets_.assign(elim_vars_.size() + 1, 0);
        for (const auto& fb : fast_bearing_entries_) {
            lm_fast_bearing_offsets_[static_cast<size_t>(fb.elim_idx + 1)]++;
        }
        for (size_t l = 0; l < elim_vars_.size(); ++l) {
            lm_fast_bearing_offsets_[l + 1] += lm_fast_bearing_offsets_[l];
        }

        // Step 5: Choose dense vs. sparse reduced solver based on size & lower-triangle density
        size_t total_block_entries = 0;
        for (const auto& blk : s_blocks_) {
            total_block_entries += static_cast<size_t>(blk.rows) * static_cast<size_t>(blk.cols);
        }
        reduced_nnz_ = static_cast<int>(total_block_entries);

        const double lower_tri_capacity = 0.5 * static_cast<double>(primary_dof_) * static_cast<double>(primary_dof_ + 1);
        const double reduced_density = (lower_tri_capacity > 0.0)
                                           ? (static_cast<double>(total_block_entries) / lower_tri_capacity)
                                           : 1.0;

        use_dense_reduced_ = (primary_dof_ <= kDenseMaxPrimaryDof) &&
                             (primary_dof_ <= kDenseAlwaysPrimaryDof || reduced_density >= kDenseDensityThreshold);

        if (use_dense_reduced_) {
            H_pp_dense_.resize(primary_dof_, primary_dof_);
            S_dense_.resize(primary_dof_, primary_dof_);
        } else {
            // Build compressed sparse matrix S_ once and cache direct valuePtr offsets for all blocks
            std::vector<Eigen::Triplet<double>> triplets;
            triplets.reserve(total_block_entries);
            for (const auto& blk : s_blocks_) {
                const int row_base = primary_vars_[static_cast<size_t>(blk.p_row)].p_col;
                const int col_base = primary_vars_[static_cast<size_t>(blk.p_col)].p_col;
                for (int c = 0; c < blk.cols; ++c) {
                    for (int r = 0; r < blk.rows; ++r) {
                        triplets.emplace_back(row_base + r, col_base + c, 0.0);
                    }
                }
            }

            S_.resize(primary_dof_, primary_dof_);
            S_.setFromTriplets(triplets.begin(), triplets.end());
            S_.makeCompressed();

            const int* s_outer = S_.outerIndexPtr();
            const int* s_inner = S_.innerIndexPtr();

            for (auto& blk : s_blocks_) {
                const int row_base = primary_vars_[static_cast<size_t>(blk.p_row)].p_col;
                const int col_base = primary_vars_[static_cast<size_t>(blk.p_col)].p_col;
                blk.col_val_base.resize(static_cast<size_t>(blk.cols));
                for (int c = 0; c < blk.cols; ++c) {
                    const int col = col_base + c;
                    const int* first = std::lower_bound(s_inner + s_outer[col], s_inner + s_outer[col + 1], row_base);
                    blk.col_val_base[static_cast<size_t>(c)] = static_cast<int>(first - s_inner);
                }
            }

            s_diag_val_idx_.resize(static_cast<size_t>(primary_dof_));
            for (int i = 0; i < primary_dof_; ++i) {
                const int* it = std::lower_bound(s_inner + s_outer[i], s_inner + s_outer[i + 1], i);
                s_diag_val_idx_[static_cast<size_t>(i)] = static_cast<int>(it - s_inner);
            }

            H_pp_values_.assign(static_cast<size_t>(S_.nonZeros()), 0.0);
        }

        b_p_.resize(primary_dof_);
        g_s_.resize(primary_dof_);
        dx_p_.resize(primary_dof_);
        max_incidences_ = max_incidences;
        J_p_scratch_.resize(max_factor_primaries);
        ensure_worker_scratch(1);

        can_use_schur_ = true;
        timings_.prepare_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prep0).count();
        return true;
    }

    void SchurSolver::ensure_worker_scratch(size_t num_workers)
    {
        num_workers = std::max<size_t>(1, num_workers);
        const size_t prev_size = worker_scratch_.size();
        if (prev_size >= num_workers) {
            return;
        }
        worker_scratch_.resize(num_workers);
        for (size_t w = prev_size; w < num_workers; ++w) {
            auto& ws = worker_scratch_[w];
            ws.W_6x3.resize(max_incidences_);
            ws.W_dyn.resize(max_incidences_);
            if (w > 0) {
                ws.vec_p.resize(primary_dof_);
                ws.H_pp_diag_6x6.resize(primary_vars_.size());
                if (use_dense_reduced_) {
                    ws.dense_mat.resize(primary_dof_, primary_dof_);
                } else {
                    ws.sparse_vals.resize(static_cast<size_t>(S_.nonZeros()), 0.0);
                }
            }
        }
    }

    void SchurSolver::assemble(const Eigen::SparseMatrix<double>& J,
                               const Eigen::VectorXd& residual,
                               ParallelExecutor* executor)
    {
        const auto t0 = std::chrono::steady_clock::now();

        if (use_dense_reduced_) {
            H_pp_dense_.setZero();
        } else {
            std::fill(H_pp_values_.begin(), H_pp_values_.end(), 0.0);
        }
        b_p_.setZero();

        const bool use_parallel =
            (executor != nullptr && executor->num_workers() > 1 && elim_vars_.size() >= kMinLandmarksForParallel);
        const size_t num_workers = use_parallel ? executor->num_workers() : 1;
        ensure_worker_scratch(num_workers);

        if (use_parallel) {
            for (size_t w = 1; w < num_workers; ++w) {
                auto& ws = worker_scratch_[w];
                ws.vec_p.setZero();
                for (auto& d6 : ws.H_pp_diag_6x6) {
                    d6.setZero();
                }
            }
        }

        const double* j_vals = J.valuePtr();
        const double* r_vals = residual.data();

        // Parallel landmark-grouped assembly: each worker owns a disjoint slice of landmarks
        // (zero locks on H_ll/b_l/E) and accumulates pose diagonal 6x6 blocks into L1-resident scratch.
        run_parallel_for(executor, elim_vars_.size(), kMinLandmarksForParallel,
                         [&](size_t w, size_t begin, size_t end) {
                             Eigen::VectorXd& b_p_target = (w == 0) ? b_p_ : worker_scratch_[w].vec_p;
                             std::vector<Mat66>* diag_target = (w == 0) ? nullptr : &worker_scratch_[w].H_pp_diag_6x6;

                             for (size_t l = begin; l < end; ++l) {
                                 auto& lm = elim_vars_[l];
                                 if (lm.fast_6x3) {
                                     lm.H_ll_3.setZero();
                                     lm.b_l_3.setZero();
                                     for (auto& E : lm.E_6x3) {
                                         E.setZero();
                                     }
                                 } else {
                                     lm.H_ll.setZero();
                                     lm.b_l.setZero();
                                     for (auto& E : lm.E_blocks) {
                                         E.setZero();
                                     }
                                 }

                                 const int fb_begin = lm_fast_bearing_offsets_[l];
                                 const int fb_end = lm_fast_bearing_offsets_[l + 1];
                                 for (int idx = fb_begin; idx < fb_end; ++idx) {
                                     const auto& fb = fast_bearing_entries_[static_cast<size_t>(idx)];
                                     if (!fb.factor->is_enabled()) {
                                         continue;
                                     }

                                     Mat36 Jp;
                                     for (int c = 0; c < 6; ++c) {
                                         const double* src = j_vals + fb.j_p_col_base[c];
                                         Jp(0, c) = src[0];
                                         Jp(1, c) = src[1];
                                         Jp(2, c) = src[2];
                                     }
                                     Eigen::Matrix3d Jl;
                                     for (int c = 0; c < 3; ++c) {
                                         const double* src = j_vals + fb.j_l_col_base[c];
                                         Jl(0, c) = src[0];
                                         Jl(1, c) = src[1];
                                         Jl(2, c) = src[2];
                                     }

                                     const Eigen::Map<const Eigen::Vector3d> r3(r_vals + fb.row_base);
                                     b_p_target.segment<6>(fb.p_col).noalias() -= Jp.transpose() * r3;

                                     if (w == 0) {
                                         if (use_dense_reduced_) {
                                             H_pp_dense_.block<6, 6>(fb.p_col, fb.p_col).noalias() += Jp.transpose() * Jp;
                                         } else {
                                             const Mat66 Hpp = Jp.transpose() * Jp;
                                             const auto& blk = s_blocks_[static_cast<size_t>(fb.s_block_idx)];
                                             for (int c = 0; c < 6; ++c) {
                                                 double* dst = H_pp_values_.data() + blk.col_val_base[static_cast<size_t>(c)];
                                                 const double* src = Hpp.col(c).data();
                                                 for (int r = 0; r < 6; ++r) {
                                                     dst[r] += src[r];
                                                 }
                                             }
                                         }
                                     } else {
                                         (*diag_target)[static_cast<size_t>(fb.p_idx)].noalias() += Jp.transpose() * Jp;
                                     }

                                     lm.H_ll_3.noalias() += Jl.transpose() * Jl;
                                     lm.b_l_3.noalias() -= Jl.transpose() * r3;
                                     lm.E_6x3[static_cast<size_t>(fb.elim_slot)].noalias() += Jp.transpose() * Jl;
                                 }
                             }
                         });

        if (use_parallel) {
            for (size_t w = 1; w < num_workers; ++w) {
                const auto& ws = worker_scratch_[w];
                b_p_ += ws.vec_p;
                for (size_t p = 0; p < primary_vars_.size(); ++p) {
                    if (primary_vars_[p].dim != 6) {
                        continue;
                    }
                    const Mat66& Hpp = ws.H_pp_diag_6x6[p];
                    if (use_dense_reduced_) {
                        const int p_col = primary_vars_[p].p_col;
                        H_pp_dense_.block<6, 6>(p_col, p_col) += Hpp;
                    } else {
                        const auto& blk = s_blocks_[static_cast<size_t>(primary_diag_s_block_idx_[p])];
                        for (int c = 0; c < 6; ++c) {
                            double* dst = H_pp_values_.data() + blk.col_val_base[static_cast<size_t>(c)];
                            const double* src = Hpp.col(c).data();
                            for (int r = 0; r < 6; ++r) {
                                dst[r] += src[r];
                            }
                        }
                    }
                }
            }
        }

        // General dynamic-size path for all other factor types
        for (const auto& entry : factor_entries_) {
            if (!entry.factor->is_enabled()) {
                continue;
            }

            const auto r_seg = residual.segment(entry.row_base, entry.rows);
            const size_t np = entry.primaries.size();
            for (size_t i = 0; i < np; ++i) {
                load_j_block(j_vals, entry.primaries[i].j_col_base, entry.rows, J_p_scratch_[i]);
                b_p_.segment(entry.primaries[i].p_col, entry.primaries[i].dim).noalias() -=
                    J_p_scratch_[i].transpose() * r_seg;
            }

            for (const auto& pp : entry.pp_pairs) {
                const auto& J_a = J_p_scratch_[static_cast<size_t>(pp.a)];
                const auto& J_b = J_p_scratch_[static_cast<size_t>(pp.b)];
                if (use_dense_reduced_) {
                    const auto& pa = entry.primaries[static_cast<size_t>(pp.a)];
                    const auto& pb = entry.primaries[static_cast<size_t>(pp.b)];
                    H_pp_dense_.block(pa.p_col, pb.p_col, pa.dim, pb.dim).noalias() += J_a.transpose() * J_b;
                } else {
                    mat_scratch_.noalias() = J_a.transpose() * J_b;
                    const auto& blk = s_blocks_[static_cast<size_t>(pp.s_block_idx)];
                    for (int c = 0; c < blk.cols; ++c) {
                        double* dst = H_pp_values_.data() + blk.col_val_base[static_cast<size_t>(c)];
                        const double* src = mat_scratch_.col(c).data();
                        for (int r = 0; r < blk.rows; ++r) {
                            dst[r] += src[r];
                        }
                    }
                }
            }

            if (entry.elim_idx >= 0) {
                load_j_block(j_vals, entry.elim_j_col_base, entry.rows, J_l_scratch_);
                auto& lm = elim_vars_[static_cast<size_t>(entry.elim_idx)];
                if (lm.fast_6x3) {
                    const Eigen::Matrix3d Jl = J_l_scratch_;
                    lm.H_ll_3.noalias() += Jl.transpose() * Jl;
                    lm.b_l_3.noalias() -= Jl.transpose() * r_seg;
                    for (size_t i = 0; i < np; ++i) {
                        const int slot = entry.primaries[i].elim_slot;
                        lm.E_6x3[static_cast<size_t>(slot)].noalias() += J_p_scratch_[i].transpose() * Jl;
                    }
                } else {
                    lm.H_ll.noalias() += J_l_scratch_.transpose() * J_l_scratch_;
                    lm.b_l.noalias() -= J_l_scratch_.transpose() * r_seg;
                    for (size_t i = 0; i < np; ++i) {
                        const int slot = entry.primaries[i].elim_slot;
                        lm.E_blocks[static_cast<size_t>(slot)].noalias() += J_p_scratch_[i].transpose() * J_l_scratch_;
                    }
                }
            }
        }
        timings_.assemble_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    double SchurSolver::gradient_inf_norm() const
    {
        double max_abs = (b_p_.size() > 0) ? b_p_.lpNorm<Eigen::Infinity>() : 0.0;
        for (const auto& lm : elim_vars_) {
            if (lm.fast_6x3) {
                max_abs = std::max(max_abs, lm.b_l_3.lpNorm<Eigen::Infinity>());
            } else if (lm.b_l.size() > 0) {
                max_abs = std::max(max_abs, lm.b_l.lpNorm<Eigen::Infinity>());
            }
        }
        return max_abs;
    }

    SchurSolveStatus SchurSolver::solve(double lambda,
                                        Eigen::VectorXd& dx_out,
                                        double* min_diag_out,
                                        double* max_diag_out,
                                        ParallelExecutor* executor)
    {
        timings_.valid = true;
        timings_.solve_calls++;
        const auto t_elim0 = std::chrono::steady_clock::now();

        // Step 1: Initialize S = H_pp + lambda * D_p (Marquardt diagonal damping) and g_s = b_p
        double* s_vals = nullptr;
        if (use_dense_reduced_) {
            S_dense_ = H_pp_dense_;
            if (lambda != 0.0) {
                for (int i = 0; i < primary_dof_; ++i) {
                    S_dense_(i, i) += lambda * std::max(H_pp_dense_(i, i), kMinMarquardtDiagonal);
                }
            }
        } else {
            s_vals = S_.valuePtr();
            std::memcpy(s_vals, H_pp_values_.data(), H_pp_values_.size() * sizeof(double));
            if (lambda != 0.0) {
                for (int i = 0; i < primary_dof_; ++i) {
                    const int diag_idx = s_diag_val_idx_[static_cast<size_t>(i)];
                    s_vals[diag_idx] +=
                        lambda * std::max(H_pp_values_[static_cast<size_t>(diag_idx)], kMinMarquardtDiagonal);
                }
            }
        }
        g_s_ = b_p_;

        const bool use_parallel_elim =
            (executor != nullptr && executor->num_workers() > 1 && elim_vars_.size() >= kMinLandmarksForParallel);
        const size_t num_workers = use_parallel_elim ? executor->num_workers() : 1;
        ensure_worker_scratch(num_workers);

        // Step 2: Eliminate each landmark block independently (parallelized across landmarks)
        run_parallel_for(executor, elim_vars_.size(), kMinLandmarksForParallel,
                         [&](size_t w, size_t begin, size_t end) {
                             auto& ws = worker_scratch_[w];
                             ws.min_diag = std::numeric_limits<double>::max();
                             ws.max_diag = 0.0;
                             ws.singular = false;

                             Eigen::MatrixXd* dense_target = nullptr;
                             double* sparse_target = nullptr;
                             Eigen::VectorXd& g_target = (w == 0) ? g_s_ : ws.vec_p;

                             if (w == 0) {
                                 dense_target = use_dense_reduced_ ? &S_dense_ : nullptr;
                                 sparse_target = use_dense_reduced_ ? nullptr : s_vals;
                             } else {
                                 ws.vec_p.setZero();
                                 if (use_dense_reduced_) {
                                     for (int c = 0; c < primary_dof_; ++c) {
                                         ws.dense_mat.col(c).tail(primary_dof_ - c).setZero();
                                     }
                                     dense_target = &ws.dense_mat;
                                 } else {
                                     std::fill(ws.sparse_vals.begin(), ws.sparse_vals.end(), 0.0);
                                     sparse_target = ws.sparse_vals.data();
                                 }
                             }

                             for (size_t l = begin; l < end; ++l) {
                                 auto& lm = elim_vars_[l];
                                 const size_t k = lm.incident_primaries.size();

                                 if (lm.fast_6x3) {
                                     Eigen::Matrix3d C = lm.H_ll_3;
                                     if (lambda != 0.0) {
                                         C(0, 0) += lambda * std::max(lm.H_ll_3(0, 0), kMinMarquardtDiagonal);
                                         C(1, 1) += lambda * std::max(lm.H_ll_3(1, 1), kMinMarquardtDiagonal);
                                         C(2, 2) += lambda * std::max(lm.H_ll_3(2, 2), kMinMarquardtDiagonal);
                                     }
                                     if (!invert_spd_3x3(C, lm.C_inv_3, ws.min_diag, ws.max_diag)) {
                                         ws.singular = true;
                                         return;
                                     }

                                     for (size_t a = 0; a < k; ++a) {
                                         ws.W_6x3[a].noalias() = lm.E_6x3[a] * lm.C_inv_3;
                                         g_target.segment<6>(lm.incident_p_cols[a]).noalias() -=
                                             ws.W_6x3[a] * lm.b_l_3;
                                     }

                                     if (use_dense_reduced_) {
                                         for (size_t a = 0; a < k; ++a) {
                                             const int row_col = lm.incident_p_cols[a];
                                             const Mat63& Wa = ws.W_6x3[a];
                                             for (size_t b = 0; b <= a; ++b) {
                                                 const int col_col = lm.incident_p_cols[b];
                                                 dense_target->block<6, 6>(row_col, col_col).noalias() -=
                                                     Wa * lm.E_6x3[b].transpose();
                                             }
                                         }
                                     } else {
                                         size_t pair_cursor = 0;
                                         for (size_t a = 0; a < k; ++a) {
                                             const Mat63& Wa = ws.W_6x3[a];
                                             for (size_t b = 0; b <= a; ++b) {
                                                 const Mat66 upd = Wa * lm.E_6x3[b].transpose();
                                                 const auto& blk =
                                                     s_blocks_[static_cast<size_t>(lm.pair_s_block_indices[pair_cursor++])];
                                                 for (int c = 0; c < 6; ++c) {
                                                     double* dst = sparse_target + blk.col_val_base[static_cast<size_t>(c)];
                                                     const double* src = upd.col(c).data();
                                                     for (int r = 0; r < 6; ++r) {
                                                         dst[r] -= src[r];
                                                     }
                                                 }
                                             }
                                         }
                                     }
                                     continue;
                                 }

                                 // General dynamic-size elimination path
                                 ws.mat_dyn = lm.H_ll;
                                 if (lambda != 0.0) {
                                     for (int d = 0; d < lm.dim; ++d) {
                                         ws.mat_dyn(d, d) += lambda * std::max(lm.H_ll(d, d), kMinMarquardtDiagonal);
                                     }
                                 }

                                 if (!invert_spd_block(ws.mat_dyn, lm.C_inv, ws.min_diag, ws.max_diag)) {
                                     ws.singular = true;
                                     return;
                                 }

                                 for (size_t a = 0; a < k; ++a) {
                                     ws.W_dyn[a].noalias() = lm.E_blocks[a] * lm.C_inv;
                                     const auto& p_info = primary_vars_[static_cast<size_t>(lm.incident_primaries[a])];
                                     g_target.segment(p_info.p_col, p_info.dim).noalias() -= ws.W_dyn[a] * lm.b_l;
                                 }

                                 if (use_dense_reduced_) {
                                     for (size_t a = 0; a < k; ++a) {
                                         const auto& pa = primary_vars_[static_cast<size_t>(lm.incident_primaries[a])];
                                         for (size_t b = 0; b <= a; ++b) {
                                             const auto& pb = primary_vars_[static_cast<size_t>(lm.incident_primaries[b])];
                                             dense_target->block(pa.p_col, pb.p_col, pa.dim, pb.dim).noalias() -=
                                                 ws.W_dyn[a] * lm.E_blocks[b].transpose();
                                         }
                                     }
                                 } else {
                                     size_t pair_cursor = 0;
                                     for (size_t a = 0; a < k; ++a) {
                                         for (size_t b = 0; b <= a; ++b) {
                                             ws.mat_dyn.noalias() = ws.W_dyn[a] * lm.E_blocks[b].transpose();
                                             const auto& blk =
                                                 s_blocks_[static_cast<size_t>(lm.pair_s_block_indices[pair_cursor++])];
                                             for (int c = 0; c < blk.cols; ++c) {
                                                 double* dst = sparse_target + blk.col_val_base[static_cast<size_t>(c)];
                                                 const double* src = ws.mat_dyn.col(c).data();
                                                 for (int r = 0; r < blk.rows; ++r) {
                                                     dst[r] -= src[r];
                                                 }
                                             }
                                         }
                                     }
                                 }
                             }
                         });

        double min_diag = std::numeric_limits<double>::max();
        double max_diag = 0.0;
        for (size_t w = 0; w < num_workers; ++w) {
            const auto& ws = worker_scratch_[w];
            if (ws.singular) {
                if (min_diag_out) *min_diag_out = 0.0;
                if (max_diag_out) *max_diag_out = max_diag;
                return SchurSolveStatus::SINGULAR;
            }
            min_diag = std::min(min_diag, ws.min_diag);
            max_diag = std::max(max_diag, ws.max_diag);
        }

        if (use_parallel_elim) {
            for (size_t w = 1; w < num_workers; ++w) {
                const auto& ws = worker_scratch_[w];
                g_s_ += ws.vec_p;
                if (use_dense_reduced_) {
                    for (int c = 0; c < primary_dof_; ++c) {
                        S_dense_.col(c).tail(primary_dof_ - c) += ws.dense_mat.col(c).tail(primary_dof_ - c);
                    }
                } else {
                    const size_t nnz = ws.sparse_vals.size();
                    const double* src = ws.sparse_vals.data();
                    for (size_t i = 0; i < nnz; ++i) {
                        s_vals[i] += src[i];
                    }
                }
            }
        }

        const auto t_ldlt0 = std::chrono::steady_clock::now();
        timings_.eliminate_s += std::chrono::duration<double>(t_ldlt0 - t_elim0).count();

        // Step 3: Solve the reduced primary system S * dx_p = g_s (dense or sparse LDLT)
        if (use_dense_reduced_) {
            dense_ldlt_.compute(S_dense_);
            if (dense_ldlt_.info() != Eigen::Success) {
                return SchurSolveStatus::FAILED;
            }
            const Eigen::VectorXd s_diag = dense_ldlt_.vectorD();
            if (s_diag.size() > 0) {
                const Eigen::VectorXd abs_s_diag = s_diag.cwiseAbs();
                min_diag = std::min(min_diag, abs_s_diag.minCoeff());
                max_diag = std::max(max_diag, abs_s_diag.maxCoeff());
            }

            if (min_diag_out) *min_diag_out = min_diag;
            if (max_diag_out) *max_diag_out = max_diag;

            if (!std::isfinite(min_diag) || min_diag < kMinHessianDiagonal) {
                return SchurSolveStatus::SINGULAR;
            }
            if ((max_diag / min_diag) > kMaxConditionEstimate) {
                return SchurSolveStatus::ILL_CONDITIONED;
            }

            dx_p_ = dense_ldlt_.solve(g_s_);
            if (!dx_p_.allFinite()) {
                return SchurSolveStatus::FAILED;
            }
        } else {
            reduced_solver_cache_.update(S_, analyzed_revision_);
            if (reduced_solver_cache_.info() != Eigen::Success) {
                return SchurSolveStatus::FAILED;
            }

            const Eigen::VectorXd s_diag = reduced_solver_cache_.vectorD();
            if (s_diag.size() > 0) {
                const Eigen::VectorXd abs_s_diag = s_diag.cwiseAbs();
                min_diag = std::min(min_diag, abs_s_diag.minCoeff());
                max_diag = std::max(max_diag, abs_s_diag.maxCoeff());
            }

            if (min_diag_out) *min_diag_out = min_diag;
            if (max_diag_out) *max_diag_out = max_diag;

            if (!std::isfinite(min_diag) || min_diag < kMinHessianDiagonal) {
                return SchurSolveStatus::SINGULAR;
            }
            if ((max_diag / min_diag) > kMaxConditionEstimate) {
                return SchurSolveStatus::ILL_CONDITIONED;
            }

            dx_p_ = reduced_solver_cache_.solve(g_s_);
            if (reduced_solver_cache_.info() != Eigen::Success || !dx_p_.allFinite()) {
                return SchurSolveStatus::FAILED;
            }
        }

        const auto t_back0 = std::chrono::steady_clock::now();
        timings_.reduced_solve_s += std::chrono::duration<double>(t_back0 - t_ldlt0).count();

        // Step 4: Scatter dx_p and back-substitute landmarks into original variable order
        // (Back-substitution is O(L) with tiny per-landmark work, so running inline avoids a barrier wakeup.)
        dx_out.resize(total_dof_);
        for (const auto& p : primary_vars_) {
            dx_out.segment(p.orig_col, p.dim) = dx_p_.segment(p.p_col, p.dim);
        }

        auto& vec_dyn = worker_scratch_[0].vec_dyn;
        for (const auto& lm : elim_vars_) {
            const size_t k = lm.incident_primaries.size();
            if (lm.fast_6x3) {
                Eigen::Vector3d rhs = lm.b_l_3;
                for (size_t a = 0; a < k; ++a) {
                    rhs.noalias() -= lm.E_6x3[a].transpose() * dx_p_.segment<6>(lm.incident_p_cols[a]);
                }
                dx_out.segment<3>(lm.orig_col).noalias() = lm.C_inv_3 * rhs;
            } else {
                vec_dyn = lm.b_l;
                for (size_t a = 0; a < k; ++a) {
                    const auto& p_info = primary_vars_[static_cast<size_t>(lm.incident_primaries[a])];
                    vec_dyn.noalias() -= lm.E_blocks[a].transpose() * dx_p_.segment(p_info.p_col, p_info.dim);
                }
                dx_out.segment(lm.orig_col, lm.dim).noalias() = lm.C_inv * vec_dyn;
            }
        }

        timings_.backsub_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_back0).count();
        return SchurSolveStatus::SUCCESS;
    }

} // namespace factorama
