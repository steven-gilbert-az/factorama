#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "factorama/bearing_observation_factor.hpp"
#include "factorama/coordinate_transform_factor.hpp"
#include "factorama/factor_graph.hpp"
#include "factorama/generic_between_factor.hpp"
#include "factorama/generic_prior_factor.hpp"
#include "factorama/generic_variable.hpp"
#include "factorama/inverse_range_bearing_factor.hpp"
#include "factorama/inverse_range_variable.hpp"
#include "factorama/landmark_variable.hpp"
#include "factorama/linear_velocity_factor.hpp"
#include "factorama/plane_factor.hpp"
#include "factorama/plane_prior_factor.hpp"
#include "factorama/plane_variable.hpp"
#include "factorama/pose_between_factors.hpp"
#include "factorama/pose_prior_factors.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/random_utils.hpp"
#include "factorama/rotation_prior_factor.hpp"
#include "factorama/rotation_variable.hpp"
#include "factorama/sparse_optimizer.hpp"

using namespace factorama;

namespace
{

    // Every benchmarked method runs exactly this many iterations. Convergence and divergence
    // early exits are disabled so timings always represent the same amount of work.
    constexpr int kBenchmarkIterations = 20;

    // Observation noise is deliberately larger than the optimizer tolerances so the problems
    // still need real work at the last iteration instead of sitting at the optimum.
    constexpr double kPosePositionNoise = 0.6;
    constexpr double kPoseRotationNoise = 0.05;
    constexpr double kLandmarkNoise = 0.8;
    constexpr double kRangeErrorFraction = 0.15;

    struct ScenarioConfig
    {
        std::string name;
        int num_poses;
        int num_landmarks;
        int num_inverse_range_landmarks;
        int num_planes;
        int euclidean_obs_per_pose;
        int inverse_range_obs_per_pose;
        int num_coordinate_pairs;
        int num_generic_between;
    };

    constexpr int kPlaneLandmarksPerPlane = 4;

    std::vector<ScenarioConfig> ScenarioCatalog()
    {
        return {
            // name,  poses, landmarks, inv_range, planes, euclid_obs, inv_obs, coord_pairs, generic_between
            {"small", 4, 8, 4, 1, 4, 2, 2, 1},
            {"medium", 14, 60, 24, 3, 41, 20, 5, 5},
            {"large", 40, 400, 60, 5, 40, 19, 10, 10},
        };
    }

    struct PlaneTruth
    {
        Eigen::Vector3d normal;
        double distance = 0.0;
    };

    std::shared_ptr<FactorGraph> BuildScenario(const ScenarioConfig& cfg)
    {
        auto graph = std::make_shared<FactorGraph>();

        std::mt19937 rng(20261108);
        std::normal_distribution<double> gauss(0.0, 1.0);
        std::uniform_real_distribution<double> uniform(-1.0, 1.0);
        auto noise = [&](double sigma) { return sigma * gauss(rng); };
        auto rand_range = [&](double min_value, double max_value) {
            return min_value + 0.5 * (uniform(rng) + 1.0) * (max_value - min_value);
        };

        int var_id = 0;
        int factor_id = 0;

        const int num_poses = cfg.num_poses;
        const int num_landmarks = cfg.num_landmarks;
        const int num_inverse_range = cfg.num_inverse_range_landmarks;
        const double max_x = 2.0 * std::max(num_poses - 1, 1);

        // ------------------------------------------------------------------
        // Ground truth trajectories. All cameras share the same orientation so a
        // single extrinsic rotation explains every consecutive orientation pair.
        // ------------------------------------------------------------------
        const Eigen::Vector3d camera_rotation(0.03, -0.02, 0.05);
        std::vector<Eigen::Matrix<double, 6, 1>> truth_poses(num_poses);
        for (int i = 0; i < num_poses; ++i) {
            Eigen::Matrix<double, 6, 1> pose;
            pose[0] = 2.0 * i;
            pose[1] = 0.8 * std::sin(0.4 * i);
            pose[2] = 0.4 * std::cos(0.3 * i);
            pose.segment<3>(3) = camera_rotation;
            truth_poses[i] = pose;
        }

        auto bearing_from = [](const Eigen::Matrix<double, 6, 1>& pose, const Eigen::Vector3d& point) {
            return (ExpMapSO3(pose.segment<3>(3)) * (point - pose.segment<3>(0))).normalized();
        };

        std::vector<std::shared_ptr<PoseVariable>> poses;
        poses.reserve(num_poses);
        for (int i = 0; i < num_poses; ++i) {
            Eigen::Matrix<double, 6, 1> init = truth_poses[i];
            for (int k = 0; k < 3; ++k) {
                init[k] += noise(kPosePositionNoise);
                init[3 + k] += noise(kPoseRotationNoise);
            }
            poses.push_back(std::make_shared<PoseVariable>(var_id++, init));
            graph->add_variable(poses.back());
        }

        // ------------------------------------------------------------------
        // Planes (mostly horizontal, used by PlaneFactor/PlanePriorFactor).
        // ------------------------------------------------------------------
        std::vector<PlaneTruth> plane_truth(cfg.num_planes);
        std::vector<std::shared_ptr<PlaneVariable>> planes;
        planes.reserve(cfg.num_planes);
        for (int q = 0; q < cfg.num_planes; ++q) {
            PlaneTruth truth;
            truth.normal = Eigen::Vector3d(0.05 * q - 0.03, 0.02 * std::sin(q + 1.0), 1.0).normalized();
            truth.distance = -truth.normal.z() * (8.0 + 2.0 * q);
            plane_truth[q] = truth;

            Eigen::Vector3d normal_init = truth.normal + Eigen::Vector3d(noise(0.02), noise(0.02), noise(0.01));
            double distance_init = truth.distance + noise(0.3);
            planes.push_back(std::make_shared<PlaneVariable>(var_id++, normal_init, distance_init));
            graph->add_variable(planes.back());
        }

        // ------------------------------------------------------------------
        // Euclidean landmarks: some placed on the planes, some random, and a few
        // pairs related by a coordinate transform.
        // ------------------------------------------------------------------
        const int plane_landmark_count = std::min(num_landmarks, cfg.num_planes * kPlaneLandmarksPerPlane);
        const int coordinate_landmark_count = 2 * cfg.num_coordinate_pairs;
        const int random_landmark_count =
            num_landmarks - plane_landmark_count - coordinate_landmark_count;
        if (random_landmark_count < 0) {
            throw std::runtime_error("Scenario '" + cfg.name + "' has too few landmarks for its plane/coordinate needs");
        }

        std::vector<Eigen::Vector3d> landmark_truth(num_landmarks);

        for (int i = 0; i < plane_landmark_count; ++i) {
            const int q = std::min(i / kPlaneLandmarksPerPlane, cfg.num_planes - 1);
            const PlaneTruth& plane = plane_truth[q];
            const double x = rand_range(-max_x, max_x);
            const double y = rand_range(-4.0, 4.0);
            const double z = -(plane.distance + plane.normal.x() * x + plane.normal.y() * y) / plane.normal.z();
            landmark_truth[i] = Eigen::Vector3d(x, y, z);
        }

        for (int i = plane_landmark_count; i < plane_landmark_count + random_landmark_count; ++i) {
            landmark_truth[i] = Eigen::Vector3d(rand_range(-max_x, max_x), rand_range(-5.0, 5.0),
                                                rand_range(7.0, 16.0));
        }

        const Eigen::Matrix3d dcm_AB_truth = ExpMapSO3(Eigen::Vector3d(0.05, -0.03, 0.08));
        const Eigen::Vector3d origin_A_truth(0.6, -0.3, 0.25);
        const double scale_truth = 1.15;

        const int coordinate_base = plane_landmark_count + random_landmark_count;
        for (int c = 0; c < cfg.num_coordinate_pairs; ++c) {
            const Eigen::Vector3d point_a(rand_range(-max_x, max_x), rand_range(-5.0, 5.0),
                                          rand_range(8.0, 14.0));
            const Eigen::Vector3d point_b = dcm_AB_truth.transpose() * (point_a + origin_A_truth) / scale_truth;
            landmark_truth[coordinate_base + 2 * c] = point_a;
            landmark_truth[coordinate_base + 2 * c + 1] = point_b;
        }

        std::vector<std::shared_ptr<LandmarkVariable>> landmarks;
        landmarks.reserve(num_landmarks);
        for (int i = 0; i < num_landmarks; ++i) {
            Eigen::Vector3d init = landmark_truth[i] + Eigen::Vector3d(noise(kLandmarkNoise), noise(kLandmarkNoise),
                                                                       noise(kLandmarkNoise));
            landmarks.push_back(std::make_shared<LandmarkVariable>(var_id++, init));
            graph->add_variable(landmarks.back());
        }

        // ------------------------------------------------------------------
        // Inverse-range landmarks, all anchored on rays from the first camera.
        // ------------------------------------------------------------------
        const Eigen::Vector3d inverse_range_origin = truth_poses[0].segment<3>(0);
        std::vector<Eigen::Vector3d> inverse_range_truth(num_inverse_range);
        std::vector<std::shared_ptr<InverseRangeVariable>> inverse_range_vars;
        inverse_range_vars.reserve(num_inverse_range);
        for (int i = 0; i < num_inverse_range; ++i) {
            const Eigen::Vector3d point(rand_range(-max_x, max_x), rand_range(-4.0, 4.0), rand_range(7.0, 16.0));
            inverse_range_truth[i] = point;

            const double range = (point - inverse_range_origin).norm();
            const double range_estimate = range * (1.0 + noise(kRangeErrorFraction));
            inverse_range_vars.push_back(std::make_shared<InverseRangeVariable>(var_id++, inverse_range_origin,
                                                                                point - inverse_range_origin,
                                                                                range_estimate));
            graph->add_variable(inverse_range_vars.back());
        }

        // ------------------------------------------------------------------
        // Calibration variables: extrinsic rotation, frame origin, scale, velocity.
        // ------------------------------------------------------------------
        auto extrinsic_rotation = std::make_shared<RotationVariable>(
            var_id++, ExpMapSO3(Eigen::Vector3d(noise(0.02), noise(0.02), noise(0.02))));
        graph->add_variable(extrinsic_rotation);

        Eigen::VectorXd translation_init(3);
        translation_init << origin_A_truth[0] + noise(0.05), origin_A_truth[1] + noise(0.05),
            origin_A_truth[2] + noise(0.05);
        auto frame_origin = std::make_shared<GenericVariable>(var_id++, translation_init);
        graph->add_variable(frame_origin);

        Eigen::VectorXd scale_init(1);
        scale_init << scale_truth + noise(0.05);
        auto scale = std::make_shared<GenericVariable>(var_id++, scale_init);
        graph->add_variable(scale);

        Eigen::VectorXd velocity_init(3);
        velocity_init << 2.0 + noise(0.1), noise(0.1), noise(0.1);
        auto velocity = std::make_shared<GenericVariable>(var_id++, velocity_init);
        graph->add_variable(velocity);

        // ------------------------------------------------------------------
        // Pose graph: absolute priors on the first pose plus position/orientation
        // chains along the trajectory.
        // ------------------------------------------------------------------
        graph->add_factor(std::make_shared<PosePositionPriorFactor>(factor_id++, poses[0].get(),
                                                                    truth_poses[0].segment<3>(0), 0.1));
        graph->add_factor(std::make_shared<PoseOrientationPriorFactor>(factor_id++, poses[0].get(),
                                                                       ExpMapSO3(camera_rotation), 0.05));

        for (int i = 1; i < num_poses; ++i) {
            Eigen::VectorXd measured_diff = truth_poses[i].segment<3>(0) - truth_poses[i - 1].segment<3>(0);
            auto diff_variable = std::make_shared<GenericVariable>(var_id++, measured_diff);
            diff_variable->set_constant(true);
            graph->add_variable(diff_variable);

            graph->add_factor(std::make_shared<PosePositionBetweenFactor>(
                factor_id++, poses[i - 1].get(), poses[i].get(), diff_variable.get(), 0.1));
            graph->add_factor(std::make_shared<PoseOrientationBetweenFactor>(
                factor_id++, poses[i - 1].get(), poses[i].get(), extrinsic_rotation.get(), 0.05));
        }

        graph->add_factor(
            std::make_shared<RotationPriorFactor>(factor_id++, extrinsic_rotation.get(), Eigen::Matrix3d::Identity(), 0.05));

        for (int i = 1; i < num_poses; ++i) {
            graph->add_factor(std::make_shared<LinearVelocityFactor>(factor_id++, poses[i - 1].get(), poses[i].get(),
                                                                     velocity.get(), 1.0, 0.5));
        }

        // ------------------------------------------------------------------
        // Bearing observations to Euclidean and inverse-range landmarks.
        // ------------------------------------------------------------------
        for (int p = 0; p < num_poses; ++p) {
            for (int j = 0; j < cfg.euclidean_obs_per_pose; ++j) {
                const int landmark_index = (p * cfg.euclidean_obs_per_pose + j) % num_landmarks;
                Eigen::Vector3d bearing = bearing_from(truth_poses[p], landmark_truth[landmark_index]);
                bearing += Eigen::Vector3d(noise(0.01), noise(0.01), noise(0.01));
                bearing.normalize();

                graph->add_factor(std::make_shared<BearingObservationFactor>(
                    factor_id++, poses[p].get(), landmarks[landmark_index].get(), bearing, 0.1));
            }

            for (int j = 0; j < cfg.inverse_range_obs_per_pose; ++j) {
                const int landmark_index = (p * cfg.inverse_range_obs_per_pose + j) % num_inverse_range;
                Eigen::Vector3d bearing = bearing_from(truth_poses[p], inverse_range_truth[landmark_index]);
                bearing += Eigen::Vector3d(noise(0.01), noise(0.01), noise(0.01));
                bearing.normalize();

                graph->add_factor(std::make_shared<InverseRangeBearingFactor>(
                    factor_id++, poses[p].get(), inverse_range_vars[landmark_index].get(), bearing, 0.1));
            }
        }

        // ------------------------------------------------------------------
        // Landmark constraints: sparse priors, plane constraints, coordinate
        // transforms and a few explicit between constraints.
        // ------------------------------------------------------------------
        // Weak absolute priors on every landmark keep the bearing-only directions well
        // conditioned even for landmarks that are far from the trajectory.
        for (int i = 0; i < num_landmarks; ++i) {
            graph->add_factor(std::make_shared<GenericPriorFactor>(factor_id++, landmarks[i].get(),
                                                                   landmark_truth[i], 2.0));
        }

        for (int i = 0; i < num_inverse_range; ++i) {
            const double inverse_range = 1.0 / (inverse_range_truth[i] - inverse_range_origin).norm();
            graph->add_factor(std::make_shared<GenericPriorFactor>(factor_id++, inverse_range_vars[i].get(),
                                                                   Eigen::VectorXd::Constant(1, inverse_range), 2.0));
        }

        for (int i = 0; i < plane_landmark_count; ++i) {
            const int q = std::min(i / kPlaneLandmarksPerPlane, cfg.num_planes - 1);
            graph->add_factor(
                std::make_shared<PlaneFactor>(factor_id++, landmarks[i].get(), planes[q].get(), 0.1));
        }

        for (int q = 0; q < cfg.num_planes; ++q) {
            graph->add_factor(std::make_shared<PlanePriorFactor>(factor_id++, planes[q].get(),
                                                                 plane_truth[q].normal, plane_truth[q].distance,
                                                                 0.05, 0.1));
            // The plane has a redundant radial direction in its 4-parameter form, so keep the
            // raw value pinned as well. Weak, but it removes the null space from J^T J.
            graph->add_factor(std::make_shared<GenericPriorFactor>(
                factor_id++, planes[q].get(), planes[q]->value(), 1.0));
        }

        for (int c = 0; c < cfg.num_coordinate_pairs; ++c) {
            const int index_a = coordinate_base + 2 * c;
            const int index_b = index_a + 1;
            graph->add_factor(std::make_shared<CoordinateTransformFactor>(
                factor_id++, extrinsic_rotation.get(), frame_origin.get(), scale.get(), landmarks[index_a].get(),
                landmarks[index_b].get(), 0.2));
        }

        for (int k = 0; k < cfg.num_generic_between; ++k) {
            const int index_a = coordinate_base + 2 * k;
            const int index_b = (index_a + 1) % num_landmarks;
            Eigen::VectorXd measured_diff = landmark_truth[index_b] - landmark_truth[index_a];
            auto diff_variable = std::make_shared<GenericVariable>(var_id++, measured_diff);
            diff_variable->set_constant(true);
            graph->add_variable(diff_variable);

            graph->add_factor(std::make_shared<GenericBetweenFactor>(
                factor_id++, landmarks[index_a].get(), landmarks[index_b].get(), diff_variable.get(), 0.2));
        }

        graph->add_factor(
            std::make_shared<GenericPriorFactor>(factor_id++, frame_origin.get(), origin_A_truth, 0.5));
        graph->add_factor(std::make_shared<GenericPriorFactor>(factor_id++, scale.get(),
                                                               Eigen::VectorXd::Constant(1, scale_truth), 0.2));

        return graph;
    }

    const char* OptimizerStatusName(OptimizerStatus status)
    {
        switch (status) {
        case OptimizerStatus::SUCCESS:
            return "SUCCESS";
        case OptimizerStatus::RUNNING:
            return "RUNNING";
        case OptimizerStatus::SINGULAR_HESSIAN:
            return "SINGULAR";
        case OptimizerStatus::ILL_CONDITIONED:
            return "ILL_COND";
        case OptimizerStatus::DIVERGED:
            return "DIVERGED";
        case OptimizerStatus::FAILED:
            return "FAILED";
        }
        return "UNKNOWN";
    }

    std::string FactorTypeLabel(const Factor& factor)
    {
        if (dynamic_cast<const LinearVelocityFactor*>(&factor) != nullptr) {
            return "linear_velocity";
        }
        if (dynamic_cast<const CoordinateTransformFactor*>(&factor) != nullptr) {
            return "coordinate_transform";
        }
        return FactorType::factor_names[factor.type()];
    }

    template <typename CountMap>
    void PrintTypeCounts(const std::string& label, const CountMap& counts)
    {
        std::cout << "  " << label << ": ";
        bool first = true;
        for (const auto& entry : counts) {
            if (!first) {
                std::cout << ", ";
            }
            std::cout << entry.first << "=" << entry.second;
            first = false;
        }
        std::cout << "\n";
    }

    void PrintScenarioSummary(const ScenarioConfig& cfg, FactorGraph& graph)
    {
        int active_variables = 0;
        int constant_variables = 0;
        std::map<std::string, int> variable_counts;
        for (const auto& variable : graph.get_all_variables()) {
            if (variable->is_constant()) {
                constant_variables++;
                continue;
            }
            active_variables++;
            variable_counts[VariableType::variable_names[variable->type()]]++;
        }

        std::map<std::string, int> factor_counts;
        for (const auto& factor : graph.get_all_factors()) {
            factor_counts[FactorTypeLabel(*factor)]++;
        }

        const Eigen::SparseMatrix<double>& jacobian = graph.compute_sparse_jacobian_matrix();
        const double density =
            100.0 * static_cast<double>(jacobian.nonZeros()) / static_cast<double>(jacobian.rows() * jacobian.cols());

        // Report the weakest Jacobian column so poorly constrained variables are easy to spot.
        double weakest_norm = std::numeric_limits<double>::infinity();
        double strongest_norm = 0.0;
        std::string weakest_variable = "-";
        for (const auto& entry : graph.layout().variable_placements()) {
            const VariablePlacement& placement = entry.second;
            if (placement.dim == 0) {
                continue;
            }
            for (int c = 0; c < placement.dim; ++c) {
                const double norm = jacobian.col(placement.index + c).norm();
                if (norm < weakest_norm) {
                    weakest_norm = norm;
                    weakest_variable = placement.variable->name();
                }
                strongest_norm = std::max(strongest_norm, norm);
            }
        }

        std::cout << "\n" << std::string(78, '-') << "\n";
        std::cout << "Scenario: " << cfg.name << "  |  " << active_variables << " active variables ("
                  << constant_variables << " constant), " << graph.get_all_factors().size() << " factors\n";
        std::cout << "  state values: " << graph.num_values() << "   residuals: " << graph.num_residuals()
                  << "   jacobian: " << jacobian.rows() << " x " << jacobian.cols() << " (" << std::fixed
                  << std::setprecision(2) << density << "% dense, " << jacobian.nonZeros() << " nnz)\n";
        std::cout << "  weakest jacobian column: " << std::scientific << std::setprecision(3) << weakest_norm << " ("
                  << weakest_variable << "), strongest: " << strongest_norm << " (ratio "
                  << std::fixed << std::setprecision(1) << strongest_norm / weakest_norm << ")\n";
        PrintTypeCounts("variable types", variable_counts);
        PrintTypeCounts("factor types  ", factor_counts);
        std::cout << std::string(78, '-') << "\n";
    }

    struct RunResult
    {
        std::string scenario;
        std::string method;
        std::string status;
        int iterations_requested = 0;
        int iterations_done = 0;
        bool valid = false;
        double initial_residual = 0.0;
        double final_residual = 0.0;
        double total_ms = 0.0;
        double ms_per_iteration = 0.0;
    };

    RunResult RunOne(const ScenarioConfig& cfg, OptimizerMethod method, const std::string& method_name)
    {
        auto graph = BuildScenario(cfg);
        graph->finalize_structure();

        OptimizerSettings settings;
        settings.method = method;
        settings.max_num_iterations = kBenchmarkIterations;
        settings.force_all_iterations = true;
        settings.step_tolerance = 0.0;
        settings.residual_tolerance = 0.0;
        settings.learning_rate = 1.0;
        settings.verbose = false;

        SparseOptimizer optimizer;
        optimizer.setup(graph, settings);

        const auto start = std::chrono::high_resolution_clock::now();
        optimizer.optimize();
        const auto end = std::chrono::high_resolution_clock::now();

        RunResult result;
        result.scenario = cfg.name;
        result.method = method_name;
        result.status = OptimizerStatusName(optimizer.current_stats_.status);
        result.iterations_requested = static_cast<int>(settings.max_num_iterations);
        result.iterations_done = optimizer.current_stats_.current_iteration;
        result.valid = optimizer.current_stats_.valid;
        result.initial_residual = optimizer.initial_stats_.residual_norm;
        result.final_residual = optimizer.current_stats_.residual_norm;
        result.total_ms = std::chrono::duration<double, std::milli>(end - start).count();
        result.ms_per_iteration = result.iterations_done > 0 ? result.total_ms / result.iterations_done : 0.0;
        return result;
    }

    void PrintResult(const RunResult& result)
    {
        const bool complete = result.valid && result.iterations_done == result.iterations_requested;

        std::cout << "  " << std::left << std::setw(20) << result.method << std::right << std::setw(7)
                  << result.iterations_done << "/" << result.iterations_requested << std::setw(12)
                  << result.status << std::setw(16) << std::scientific
                  << std::setprecision(3) << result.initial_residual << std::setw(16)
                  << result.final_residual << std::fixed << std::setprecision(2) << std::setw(12)
                  << result.total_ms << std::setw(12) << result.ms_per_iteration << "\n";

        if (!complete) {
            std::cout << "      WARNING: stopped after " << result.iterations_done << " of "
                      << result.iterations_requested << " iterations (status: " << result.status << ")\n";
        }
    }

    void PrintHeader()
    {
        std::cout << "\n" << std::string(78, '=') << "\n";
        std::cout << "                      FACTORAMA SOLVER BENCHMARK\n";
        std::cout << std::string(78, '=') << "\n";
        std::cout << "Each method runs exactly " << kBenchmarkIterations
                  << " iterations (early convergence/divergence exits disabled).\n";
    }

    void PrintUsage(const char* program)
    {
        std::cout << "Usage: " << program << " [--small] [--medium] [--large]\n"
                  << "\n"
                  << "Runs the small, medium and large 3D factor graph benchmarks. Passing one or more\n"
                  << "scenario flags limits the run to those scenarios. With no flags all three run.\n";
    }

    std::vector<ScenarioConfig> SelectScenarios(int argc, char** argv, bool& show_help)
    {
        const std::vector<ScenarioConfig> catalog = ScenarioCatalog();
        show_help = false;

        if (argc <= 1) {
            return catalog;
        }

        std::vector<ScenarioConfig> selected;
        for (int i = 1; i < argc; ++i) {
            const std::string argument(argv[i]);
            if (argument == "--help" || argument == "-h") {
                show_help = true;
                continue;
            }

            const std::string flag = argument.size() > 2 && argument.rfind("--", 0) == 0 ? argument.substr(2) : "";
            auto it = std::find_if(catalog.begin(), catalog.end(),
                                   [&flag](const ScenarioConfig& cfg) { return cfg.name == flag; });
            if (!flag.empty() && it != catalog.end()) {
                if (std::find_if(selected.begin(), selected.end(), [&it](const ScenarioConfig& cfg) {
                        return cfg.name == it->name;
                    }) == selected.end()) {
                    selected.push_back(*it);
                }
            } else {
                throw std::runtime_error("Unknown argument: " + argument);
            }
        }

        if (!show_help && selected.empty()) {
            return catalog;
        }
        return selected;
    }

} // namespace

int main(int argc, char** argv)
{
    try {
        bool show_help = false;
        const std::vector<ScenarioConfig> scenarios = SelectScenarios(argc, argv, show_help);
        if (show_help) {
            PrintUsage(argv[0]);
            return 0;
        }

        PrintHeader();

        struct MethodChoice
        {
            const char* name;
            OptimizerMethod method;
        };
        const MethodChoice methods[] = {
            {"GaussNewton", OptimizerMethod::GaussNewton},
            {"LevenbergMarquardt", OptimizerMethod::LevenbergMarquardt},
        };

        std::vector<RunResult> all_results;
        all_results.reserve(scenarios.size() * 2);

        for (const ScenarioConfig& cfg : scenarios) {
            auto graph = BuildScenario(cfg);
            graph->finalize_structure();
            PrintScenarioSummary(cfg, *graph);

            std::cout << "  " << std::left << std::setw(20) << "method" << std::right << std::setw(10)
                      << "iters" << std::setw(12) << "status" << std::setw(16) << "initial res"
                      << std::setw(16) << "final res" << std::setw(12) << "total ms" << std::setw(12)
                      << "ms/iter" << "\n";
            std::cout << "  " << std::string(94, '-') << "\n";

            for (const MethodChoice& choice : methods) {
                const RunResult result = RunOne(cfg, choice.method, choice.name);
                PrintResult(result);
                all_results.push_back(result);
            }
        }

        std::cout << "\n" << std::string(78, '=') << "\n";
        std::cout << "SUMMARY\n";
        std::cout << std::string(78, '=') << "\n";
        bool all_complete = true;
        for (const RunResult& result : all_results) {
            const bool complete = result.valid && result.iterations_done == result.iterations_requested;
            all_complete = all_complete && complete;
        }

        if (all_complete) {
            std::cout << "All runs completed the requested " << kBenchmarkIterations << " iterations.\n";
        } else {
            std::cout << "WARNING: at least one run stopped before the requested iteration count; timings for\n"
                      << "those runs are not directly comparable.\n";
        }

        std::cout << "\n" << std::left << std::setw(12) << "scenario" << std::setw(22) << "method"
                  << std::setw(12) << "total ms" << std::setw(12) << "ms/iter" << "\n";
        std::cout << std::string(58, '-') << "\n";
        for (const RunResult& result : all_results) {
            std::cout << std::left << std::setw(12) << result.scenario << std::setw(22) << result.method
                      << std::fixed << std::setprecision(2) << std::setw(12) << result.total_ms << std::setw(12)
                      << result.ms_per_iteration << "\n";
        }

        return all_complete ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        PrintUsage(argv[0]);
        return 1;
    }
}
