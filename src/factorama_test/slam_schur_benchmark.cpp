#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "factorama/bearing_observation_factor.hpp"
#include "factorama/factor_graph.hpp"
#include "factorama/kernels.hpp"
#include "factorama/pose_between_factors.hpp"
#include "factorama/pose_prior_factors.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/position_variable.hpp"
#include "factorama/random_utils.hpp"
#include "factorama/sparse_optimizer.hpp"

using namespace factorama;

namespace
{
    constexpr int kBenchmarkIterations = 15;

    struct SlamScenarioConfig
    {
        std::string name;
        int num_keyframes;
        int target_landmarks;
        double arena_half_n;
        double arena_half_e;
        double orbit_radius;
        double altitude_agl;
        double fov_deg;
        double pitch_down_deg;
        double max_obs_range;
        bool corridor = false;
    };

    std::vector<SlamScenarioConfig> ScenarioCatalog()
    {
        return {
            // name,      kfs,  lms,  half_n, half_e, orbit_r, alt,   fov,  pitch, max_r, corridor
            {"small",     20,   250,   55.0,   55.0,   26.0,   22.0,  72.0, 52.0,  75.0, false},
            {"medium",    40,   700,   75.0,   75.0,   38.0,   26.0,  72.0, 52.0,  85.0, false},
            {"large",     60,  1500,   95.0,   95.0,   50.0,   30.0,  72.0, 52.0,  95.0, false},
            {"corridor", 120,  2000,  240.0,   45.0,  190.0,   24.0,  72.0, 52.0,  70.0, true},
        };
    }

    // Smooth rolling hills in local NED (modeled after factorama_apps/slam_backend/demo/slam_demo_runner.cpp)
    double TerrainHeight(double north, double east)
    {
        double h = 3.0;
        h += 2.8 * std::sin(0.05 * north + 0.03 * east) * std::cos(0.045 * east - 0.02 * north);
        h += 1.6 * std::cos(0.08 * north - 0.06 * east + 0.5);
        h += 0.8 * std::sin(0.12 * north + 0.09 * east - 0.4);
        return std::max(0.0, h);
    }

    // Camera DCM (NED -> Camera optical frame: +X right, +Y down, +Z forward)
    Eigen::Matrix3d MakeCameraDcmCW(double yaw_rad, double pitch_down_rad)
    {
        const Eigen::Vector3d f_horiz(std::cos(yaw_rad), std::sin(yaw_rad), 0.0);
        const Eigen::Vector3d right_W(-std::sin(yaw_rad), std::cos(yaw_rad), 0.0);
        const Eigen::Vector3d z_W = (std::cos(pitch_down_rad) * f_horiz +
                                     std::sin(pitch_down_rad) * Eigen::Vector3d::UnitZ()).normalized();
        const Eigen::Vector3d x_W = right_W.normalized();
        const Eigen::Vector3d y_W = z_W.cross(x_W).normalized();

        Eigen::Matrix3d dcm_CW;
        dcm_CW.row(0) = x_W.transpose();
        dcm_CW.row(1) = y_W.transpose();
        dcm_CW.row(2) = z_W.transpose();
        return dcm_CW;
    }

    struct BuiltSlamGraph
    {
        std::shared_ptr<FactorGraph> graph;
        int num_keyframes = 0;
        int num_landmarks = 0;
        int num_bearing_factors = 0;
        int num_odom_factors = 0;
    };

    BuiltSlamGraph BuildSlamScenario(const SlamScenarioConfig& cfg)
    {
        std::mt19937 rng(20261216);
        std::normal_distribution<double> gauss(0.0, 1.0);
        std::uniform_real_distribution<double> uni(-1.0, 1.0);

        auto noise = [&](double sigma) { return sigma * gauss(rng); };

        // 1. Generate closed meandering loop trajectory (1.25 laps so start/end overlap for loop closure)
        struct TruthPose
        {
            Eigen::Vector3d pos_W;
            Eigen::Matrix3d dcm_CW;
        };

        const double pitch_rad = cfg.pitch_down_deg * M_PI / 180.0;
        const double tan_half_fov_x = std::tan(0.5 * cfg.fov_deg * M_PI / 180.0);
        const double tan_half_fov_y = tan_half_fov_x * 0.75; // 4:3 aspect ratio

        std::vector<TruthPose> truth_poses(static_cast<size_t>(cfg.num_keyframes));
        auto sample_xy = [&](double u) -> std::pair<double, double> {
            if (cfg.corridor) {
                // Elongated stadium loop along North axis (sparse banded covisibility + revisit)
                const double theta = 2.0 * M_PI * u;
                const double north = cfg.orbit_radius * std::cos(theta);
                const double east = 18.0 * std::sin(theta) + 6.0 * std::sin(4.0 * theta);
                return {north, east};
            }
            const double theta = 2.5 * M_PI * u; // 1.25 orbits for natural revisit loop closure
            const double r = cfg.orbit_radius * (1.0 + 0.18 * std::sin(3.0 * theta));
            return {r * std::cos(theta), r * std::sin(theta)};
        };

        for (int k = 0; k < cfg.num_keyframes; ++k) {
            const double u = static_cast<double>(k) / static_cast<double>(cfg.num_keyframes);
            const auto [north, east] = sample_xy(u);
            const double alt = cfg.altitude_agl + 2.5 * std::sin(4.0 * M_PI * u);
            const double down = -(TerrainHeight(north, east) + alt);

            const auto [north2, east2] = sample_xy(u + 1e-4);
            const double yaw = std::atan2(east2 - east, north2 - north) + (cfg.corridor ? 0.0 : 0.25);

            truth_poses[static_cast<size_t>(k)] = {Eigen::Vector3d(north, east, down),
                                                   MakeCameraDcmCW(yaw, pitch_rad)};
        }

        // 2. Sprinkle candidate 3D landmarks on terrain until we get target_landmarks observed by >= 2 keyframes
        struct LandmarkData
        {
            Eigen::Vector3d pos_W;
            std::vector<int> observer_kfs;
        };

        std::vector<LandmarkData> landmarks;
        landmarks.reserve(static_cast<size_t>(cfg.target_landmarks));

        const int max_attempts = cfg.target_landmarks * 25;
        for (int attempt = 0; attempt < max_attempts && static_cast<int>(landmarks.size()) < cfg.target_landmarks; ++attempt) {
            const double north = uni(rng) * cfg.arena_half_n;
            const double east = uni(rng) * cfg.arena_half_e;
            const double down = -TerrainHeight(north, east) + uni(rng) * 1.5;
            const Eigen::Vector3d p_W(north, east, down);

            std::vector<int> observers;
            for (int k = 0; k < cfg.num_keyframes; ++k) {
                const auto& tp = truth_poses[static_cast<size_t>(k)];
                const Eigen::Vector3d p_C = tp.dcm_CW * (p_W - tp.pos_W);
                const double z = p_C.z();
                if (z <= 3.0 || z > cfg.max_obs_range) {
                    continue;
                }
                if (std::abs(p_C.x()) <= z * tan_half_fov_x && std::abs(p_C.y()) <= z * tan_half_fov_y) {
                    observers.push_back(k);
                }
            }

            if (observers.size() >= 2) {
                // Require minimum parallax (>= 4 deg) between widest-baseline observers,
                // matching real SLAM triangulation gating so every landmark is well-conditioned.
                double max_cos = 1.0;
                for (size_t i = 0; i < observers.size(); ++i) {
                    const Eigen::Vector3d r_i = (p_W - truth_poses[static_cast<size_t>(observers[i])].pos_W).normalized();
                    for (size_t j = i + 1; j < observers.size(); ++j) {
                        const Eigen::Vector3d r_j = (p_W - truth_poses[static_cast<size_t>(observers[j])].pos_W).normalized();
                        max_cos = std::min(max_cos, r_i.dot(r_j));
                    }
                }
                if (max_cos <= std::cos(4.0 * M_PI / 180.0)) {
                    landmarks.push_back({p_W, std::move(observers)});
                }
            }
        }

        // 3. Build FactorGraph with perturbed initial estimates (simulating realistic SLAM drift)
        auto graph = std::make_shared<FactorGraph>();
        const double bearing_sigma = 0.004; // ~2.5 px on 640px camera
        auto huber = std::make_shared<HuberKernel>(2.5);

        std::vector<std::shared_ptr<PoseVariable>> pose_vars;
        pose_vars.reserve(static_cast<size_t>(cfg.num_keyframes));

        Eigen::Vector3d drift_pos = Eigen::Vector3d::Zero();
        for (int k = 0; k < cfg.num_keyframes; ++k) {
            const auto& tp = truth_poses[static_cast<size_t>(k)];
            if (k == 0) {
                auto p0 = graph->emplace_variable<PoseVariable>(tp.pos_W, tp.dcm_CW);
                p0->set_constant(true);
                pose_vars.push_back(p0);
            } else {
                drift_pos += Eigen::Vector3d(noise(0.08), noise(0.08), noise(0.05));
                const Eigen::Vector3d init_pos = tp.pos_W + drift_pos + Eigen::Vector3d(noise(0.15), noise(0.15), noise(0.10));
                const Eigen::Vector3d rot_pert(noise(0.015), noise(0.015), noise(0.015));
                const Eigen::Matrix3d init_dcm = ExpMapSO3(rot_pert) * tp.dcm_CW;
                pose_vars.push_back(graph->emplace_variable<PoseVariable>(init_pos, init_dcm));
            }
        }

        // Consecutive keyframe odometry factors (PoseBetweenFactor)
        int num_odom = 0;
        for (int k = 0; k + 1 < cfg.num_keyframes; ++k) {
            const auto& ta = truth_poses[static_cast<size_t>(k)];
            const auto& tb = truth_poses[static_cast<size_t>(k + 1)];
            const Eigen::Vector3d dp_W = tb.pos_W - ta.pos_W;
            const Eigen::Vector3d dp_A = ta.dcm_CW * dp_W + Eigen::Vector3d(noise(0.04), noise(0.04), noise(0.04));
            const Eigen::Matrix3d dR_BA = ExpMapSO3(Eigen::Vector3d(noise(0.005), noise(0.005), noise(0.005))) *
                                          (tb.dcm_CW * ta.dcm_CW.transpose());

            auto meas_between = graph->emplace_variable<PoseVariable>(dp_A, dR_BA);
            meas_between->set_constant(true);
            graph->emplace_factor<PoseBetweenFactor>(
                pose_vars[static_cast<size_t>(k)],
                pose_vars[static_cast<size_t>(k + 1)],
                meas_between,
                0.10,
                0.02,
                true);
            num_odom++;
        }

        // Landmark PositionVariables + BearingObservationFactors (with Huber kernel)
        int num_bearings = 0;
        for (const auto& lm : landmarks) {
            const Eigen::Vector3d init_lm = lm.pos_W + Eigen::Vector3d(noise(0.45), noise(0.45), noise(0.45));
            auto lm_var = graph->emplace_variable<PositionVariable>(init_lm);

            for (int kf : lm.observer_kfs) {
                const auto& tp = truth_poses[static_cast<size_t>(kf)];
                Eigen::Vector3d b_true = (tp.dcm_CW * (lm.pos_W - tp.pos_W)).normalized();
                Eigen::Vector3d b_noisy = (b_true + Eigen::Vector3d(noise(bearing_sigma), noise(bearing_sigma), noise(bearing_sigma))).normalized();
                auto f = graph->emplace_factor<BearingObservationFactor>(
                    pose_vars[static_cast<size_t>(kf)], lm_var, b_noisy, bearing_sigma);
                f->set_kernel(huber);
                num_bearings++;
            }
        }

        graph->finalize_structure();
        return {graph, cfg.num_keyframes, static_cast<int>(landmarks.size()), num_bearings, num_odom};
    }

    struct BenchResult
    {
        std::string scenario;
        std::string method_label;
        int iters = 0;
        double initial_chi2 = 0.0;
        double final_chi2 = 0.0;
        double total_ms = 0.0;
        double ms_per_iter = 0.0;
        SparseOptimizer::PhaseTimings phases;
        SchurSolver::BreakdownTimings schur_timings;
        int reduced_nnz = 0;
        int reduced_dof = 0;
        bool reduced_dense = false;
        Eigen::VectorXd final_x;
        bool ok = false;
    };

    BenchResult RunBench(const SlamScenarioConfig& cfg,
                         OptimizerMethod method,
                         LinearSolverType solver,
                         const std::string& label)
    {
        auto built = BuildSlamScenario(cfg);

        OptimizerSettings settings;
        settings.method = method;
        settings.linear_solver = solver;
        settings.max_num_iterations = kBenchmarkIterations;
        settings.force_all_iterations = true;
        settings.step_tolerance = 0.0;
        settings.residual_tolerance = 0.0;
        settings.verbose = false;

        SparseOptimizer opt;
        opt.setup(built.graph, settings);

        const auto t0 = std::chrono::high_resolution_clock::now();
        opt.optimize();
        const auto t1 = std::chrono::high_resolution_clock::now();

        BenchResult r;
        r.scenario = cfg.name;
        r.method_label = label;
        r.iters = opt.current_stats_.current_iteration;
        r.initial_chi2 = opt.initial_stats_.chi2;
        r.final_chi2 = opt.current_stats_.chi2;
        r.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        r.ms_per_iter = r.iters > 0 ? r.total_ms / r.iters : 0.0;
        r.phases = opt.phase_timings();
        r.schur_timings = opt.schur_solver().timings();
        r.reduced_nnz = opt.schur_solver().reduced_nnz();
        r.reduced_dof = opt.schur_solver().primary_dof();
        r.reduced_dense = opt.schur_solver().uses_dense_reduced_solver();
        r.final_x = built.graph->get_variable_vector();
        r.ok = opt.current_stats_.valid && r.iters == kBenchmarkIterations;
        return r;
    }

    void PrintPhaseRow(const BenchResult& r)
    {
        const double res_ms = r.phases.residual_s * 1e3;
        const double jac_ms = r.phases.jacobian_s * 1e3;
        const double hes_ms = r.phases.hessian_s * 1e3;
        const double slv_ms = r.phases.solve_s * 1e3;
        const double upd_ms = r.phases.update_vars_s * 1e3;

        std::cout << "  " << std::left << std::setw(22) << r.method_label
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(9) << r.total_ms
                  << std::setw(9) << r.ms_per_iter
                  << std::setw(9) << res_ms
                  << std::setw(9) << jac_ms
                  << std::setw(9) << hes_ms
                  << std::setw(9) << slv_ms
                  << std::setw(8) << upd_ms
                  << std::setw(14) << std::scientific << std::setprecision(3) << r.final_chi2
                  << "\n";
    }
} // namespace

int main()
{
    std::cout << "==================================================================================================\n";
    std::cout << "FACTORAMA SLAM BENCHMARK: SparseLDLT vs SchurComplement (" << kBenchmarkIterations << " fixed iters)\n";
    std::cout << "==================================================================================================\n";

    for (const auto& cfg : ScenarioCatalog()) {
        auto preview = BuildSlamScenario(cfg);
        const int pose_dof = (preview.num_keyframes - 1) * 6;
        const int lm_dof = preview.num_landmarks * 3;
        const double avg_obs_per_kf = static_cast<double>(preview.num_bearing_factors) / preview.num_keyframes;
        const double avg_obs_per_lm = static_cast<double>(preview.num_bearing_factors) / std::max(1, preview.num_landmarks);

        std::cout << "\nScenario [" << cfg.name << "]: "
                  << preview.num_keyframes << " keyframes (" << pose_dof << " DOF), "
                  << preview.num_landmarks << " landmarks (" << lm_dof << " DOF) | "
                  << preview.num_bearing_factors << " bearing obs ("
                  << std::fixed << std::setprecision(1) << avg_obs_per_kf << "/kf, "
                  << avg_obs_per_lm << "/lm), "
                  << preview.num_odom_factors << " odom factors\n";
        std::cout << "  Total active DOF: " << preview.graph->num_values()
                  << " | Residuals: " << preview.graph->num_residuals() << "\n";
        std::cout << "  " << std::left << std::setw(22) << "Method"
                  << std::right
                  << std::setw(9) << "total_ms"
                  << std::setw(9) << "ms/iter"
                  << std::setw(9) << "res_ms"
                  << std::setw(9) << "jac_ms"
                  << std::setw(9) << "hess_ms"
                  << std::setw(9) << "solve_ms"
                  << std::setw(8) << "upd_ms"
                  << std::setw(14) << "final_chi2"
                  << "\n";
        std::cout << "  " << std::string(96, '-') << "\n";

        const auto lm_ldlt = RunBench(cfg, OptimizerMethod::LevenbergMarquardt, LinearSolverType::SparseLDLT, "LM + SparseLDLT");
        const auto lm_schur = RunBench(cfg, OptimizerMethod::LevenbergMarquardt, LinearSolverType::SchurComplement, "LM + Schur");
        PrintPhaseRow(lm_ldlt);
        PrintPhaseRow(lm_schur);

        const double lm_speedup = lm_ldlt.total_ms / std::max(1e-9, lm_schur.total_ms);
        const double lm_lin_ldlt = (lm_ldlt.phases.hessian_s + lm_ldlt.phases.solve_s) * 1e3;
        const double lm_lin_schur = (lm_schur.phases.hessian_s + lm_schur.phases.solve_s) * 1e3;
        const double lm_lin_speedup = lm_lin_ldlt / std::max(1e-9, lm_lin_schur);
        const double lm_dx_diff = (lm_schur.final_x - lm_ldlt.final_x).norm();

        std::cout << "  --> LM speedup: " << std::fixed << std::setprecision(2) << lm_speedup << "x total | "
                  << lm_lin_speedup << "x (hess+solve: " << lm_lin_ldlt << " -> " << lm_lin_schur << " ms) | "
                  << "iters=" << lm_ldlt.iters << "/" << lm_schur.iters << " | "
                  << "||x_diff|| = " << std::scientific << std::setprecision(2) << lm_dx_diff << "\n";
        std::cout << "      Schur breakdown (calls=" << lm_schur.schur_timings.solve_calls
                  << ", S=" << lm_schur.reduced_dof << "x" << lm_schur.reduced_dof
                  << " " << (lm_schur.reduced_dense ? "DENSE" : "SPARSE")
                  << " nnz=" << lm_schur.reduced_nnz << "): " << std::fixed << std::setprecision(2)
                  << "prep=" << lm_schur.schur_timings.prepare_s * 1e3 << "ms, "
                  << "asm=" << lm_schur.schur_timings.assemble_s * 1e3 << "ms, "
                  << "elim=" << lm_schur.schur_timings.eliminate_s * 1e3 << "ms, "
                  << "ldlt=" << lm_schur.schur_timings.reduced_ldlt_s * 1e3 << "ms, "
                  << "backsub=" << lm_schur.schur_timings.backsub_s * 1e3 << "ms\n";

        const auto gn_ldlt = RunBench(cfg, OptimizerMethod::GaussNewton, LinearSolverType::SparseLDLT, "GN + SparseLDLT");
        const auto gn_schur = RunBench(cfg, OptimizerMethod::GaussNewton, LinearSolverType::SchurComplement, "GN + Schur");
        PrintPhaseRow(gn_ldlt);
        PrintPhaseRow(gn_schur);

        const double gn_speedup = gn_ldlt.total_ms / std::max(1e-9, gn_schur.total_ms);
        const double gn_lin_ldlt = (gn_ldlt.phases.hessian_s + gn_ldlt.phases.solve_s) * 1e3;
        const double gn_lin_schur = (gn_schur.phases.hessian_s + gn_schur.phases.solve_s) * 1e3;
        const double gn_lin_speedup = gn_lin_ldlt / std::max(1e-9, gn_lin_schur);
        const double gn_dx_diff = (gn_schur.final_x - gn_ldlt.final_x).norm();

        std::cout << "  --> GN speedup: " << std::fixed << std::setprecision(2) << gn_speedup << "x total | "
                  << gn_lin_speedup << "x (hess+solve: " << gn_lin_ldlt << " -> " << gn_lin_schur << " ms) | "
                  << "||x_diff|| = " << std::scientific << std::setprecision(2) << gn_dx_diff << "\n";
    }

    return 0;
}
