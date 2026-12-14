#include <catch2/catch_test_macros.hpp>
#include <random>
#include <functional>
#include "factorama/pose_variable.hpp"
#include "factorama/pose_2d_variable.hpp"
#include "factorama/position_variable.hpp"
#include "factorama/generic_variable.hpp"
#include "factorama/inverse_range_variable.hpp"
#include "factorama/plane_variable.hpp"
#include "factorama/rotation_variable.hpp"
#include "factorama/bearing_observation_factor.hpp"
#include "factorama/bearing_observation_factor_2d.hpp"
#include "factorama/inverse_range_bearing_factor.hpp"
#include "factorama/bearing_projection_factor_2d.hpp"
#include "factorama/plane_factor.hpp"
#include "factorama/plane_prior_factor.hpp"
#include "factorama/pose_2d_prior_factor.hpp"
#include "factorama/pose_2d_between_factor.hpp"
#include "factorama/range_bearing_factor_2d.hpp"
#include "factorama/generic_prior_factor.hpp"
#include "factorama/coordinate_transform_factor.hpp"
#include "factorama/linear_difference_factor.hpp"
#include "factorama/marginalization_prior_factor.hpp"
#include "factorama/kernels.hpp"
#include "factorama/numerical_jacobian.hpp"
#include "factorama/factor_graph.hpp"
#include "factorama/sparse_optimizer.hpp"
#include "factorama/kinematic_state.hpp"
#include "factorama_test/test_utils.hpp"
using namespace factorama;

// Test scenario configuration
struct TestScenario
{
    std::string name;
    std::function<FactorGraph()> create_graph;
    OptimizerSettings settings;
    bool should_run_jacobian_test = false;
    double jacobian_tolerance = 1e-6;
    bool verbose_output = false;
    bool expect_failure = false; // If true, expect optimizer to fail with invalid status
};

// Optimization result structure
struct OptimizationResult
{
    double initial_norm;
    double final_norm;
    bool converged;
    std::string details;
};

// Common optimization test pipeline
OptimizationResult run_optimization_test(FactorGraph graph, const OptimizerSettings& settings,
                                         bool run_jacobian_test = false, double jacobian_tol = 1e-6,
                                         bool verbose = false, bool expect_failure = false)
{
    OptimizationResult result;

    graph.finalize_structure();

    if (verbose) {
        std::cout << "**** INITIAL FACTOR GRAPH ****" << std::endl;
        graph.print_structure();
        graph.print_variables();
    }

    // Run jacobian test if requested (only for non-failure cases)
    if (run_jacobian_test && !expect_failure) {
        REQUIRE(graph.detailed_factor_test(jacobian_tol, true));
    }


    // Get initial residual norm
    result.initial_norm = graph.compute_full_residual_vector().norm();

    // Create copy for optimization
    std::shared_ptr<FactorGraph> graph_copy = std::make_shared<FactorGraph>(graph);
    graph_copy->finalize_structure();

    // Run optimization
    SparseOptimizer optimizer;
    optimizer.setup(graph_copy, settings);
    optimizer.optimize();

    if (expect_failure) {
        // Check that optimization failed with appropriate status
        std::cout << "Optimizer status: " << static_cast<int>(optimizer.current_stats_.status) << std::endl;
        std::cout << "Optimizer valid: " << optimizer.current_stats_.valid << std::endl;
        REQUIRE(optimizer.current_stats_.valid == false);
        REQUIRE((optimizer.current_stats_.status == OptimizerStatus::SINGULAR_HESSIAN ||
                 optimizer.current_stats_.status == OptimizerStatus::ILL_CONDITIONED ||
                 optimizer.current_stats_.status == OptimizerStatus::FAILED));
    } else {
        // Check that optimization status is SUCCESS
        REQUIRE(optimizer.current_stats_.status == OptimizerStatus::SUCCESS);
        REQUIRE(optimizer.current_stats_.valid == true);
    }

    // Get final residual norm
    result.final_norm = graph_copy->compute_full_residual_vector().norm();
    result.converged = (result.final_norm < result.initial_norm);

    if (verbose) {
        std::cout << "**** FINAL FACTOR GRAPH ****" << std::endl;
        graph_copy->print_variables();
    }

    // Test covariance estimation (should not crash) - only for successful optimizations
    if (verbose && !expect_failure) {
        std::cout << "**** TESTING COVARIANCE ESTIMATION ****" << std::endl;
        optimizer.print_all_covariances();
    }

    // Run post-optimization jacobian test if requested (only for non-failure cases)
    if (run_jacobian_test && !expect_failure) {
        REQUIRE(graph_copy->detailed_factor_test(jacobian_tol, true));
    }

    return result;
}


TEST_CASE("Consolidated Integration Tests")
{
    std::cout << "\n=== Running Consolidated Integration Tests ===" << std::endl;

    // Define all test scenarios
    std::vector<TestScenario> scenarios;

    // Scenario 1: Basic pose optimization
    {
        OptimizerSettings settings1;
        settings1.method = OptimizerMethod::GaussNewton;
        settings1.verbose = true;
        scenarios.push_back({"Full optimization with pose variables",
                             []() {
                                 std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                                 std::vector<Eigen::Vector3d> gt_landmark_positions;
                                 CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
                                 return CreateGraphWithLandmarks(gt_camera_poses, gt_landmark_positions, true, false,
                                                                 true);
                             },
                             settings1, false, 1e-6, true});
    }

    // Scenario 2: Basic pose optimization (second test)
    {
        OptimizerSettings settings2;
        settings2.method = OptimizerMethod::GaussNewton;
        settings2.verbose = true;
        scenarios.push_back({"Full optimization with pose variables - second test",
                             []() {
                                 std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                                 std::vector<Eigen::Vector3d> gt_landmark_positions;
                                 CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
                                 return CreateGraphWithLandmarks(gt_camera_poses, gt_landmark_positions, true, false,
                                                                 true);
                             },
                             settings2, false, 1e-6, true});
    }

    // Scenario 3: Inverse range variables
    {
        OptimizerSettings settings3;
        settings3.method = OptimizerMethod::LevenbergMarquardt;
        settings3.verbose = true;
        scenarios.push_back({"Full optimization with inverse range variables",
                             []() {
                                 std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                                 std::vector<Eigen::Vector3d> gt_landmark_positions;
                                 CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
                                 return CreateGraphWithInverseRangeVariables(gt_camera_poses, gt_landmark_positions,
                                                                             true, false, true);
                             },
                             settings3, false, 1e-6, true});
    }

    // Scenario 4: Inverse range with constant poses
    {
        OptimizerSettings settings4;
        settings4.method = OptimizerMethod::GaussNewton;
        settings4.verbose = true;
        scenarios.push_back({"Full optimization with inverse range variables (Camera poses held constant)",
                             []() {
                                 std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                                 std::vector<Eigen::Vector3d> gt_landmark_positions;
                                 CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
                                 return CreateGraphWithInverseRangeVariables(gt_camera_poses, gt_landmark_positions,
                                                                             true, true, true);
                             },
                             settings4, false, 1e-6, true});
    }

    // Scenario 5: Larger planar problem with jacobian testing
    {
        OptimizerSettings settings5;
        settings5.method = OptimizerMethod::LevenbergMarquardt;
        settings5.learning_rate = 1.0;
        settings5.verbose = true;
        scenarios.push_back({"Full optimization with inverse range variables (larger planar problem)",
                             []() {
                                 std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                                 std::vector<Eigen::Vector3d> gt_landmark_positions;
                                 CreatePlanarScenario(gt_camera_poses, gt_landmark_positions);
                                 return CreateGraphWithInverseRangeVariables(gt_camera_poses, gt_landmark_positions,
                                                                             true, true, true, 0.004, 5.0);
                             },
                             settings5, true, 1e-6, true});
    }

    // Scenario 6: Inverse range with prior factors
    {
        OptimizerSettings settings6;
        settings6.method = OptimizerMethod::GaussNewton;
        settings6.verbose = true;
        scenarios.push_back({"Full optimization with inverse range variables (and prior factors!)",
                             []() {
                                 std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                                 std::vector<Eigen::Vector3d> gt_landmark_positions;
                                 CreatePlanarScenario(gt_camera_poses, gt_landmark_positions);
                                 return CreateGraphWithInverseRangeVariables(gt_camera_poses, gt_landmark_positions,
                                                                             true, false, true, 0.005, 5.0);
                             },
                             settings6, false, 1e-6, true});
    }

    // Scenario 7: Prior factors with landmarks
    {
        OptimizerSettings settings7;
        settings7.method = OptimizerMethod::GaussNewton;
        settings7.verbose = true;
        scenarios.push_back({"Full optimization with prior factors!",
                             []() {
                                 std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                                 std::vector<Eigen::Vector3d> gt_landmark_positions;
                                 CreatePlanarScenario(gt_camera_poses, gt_landmark_positions);
                                 return CreateGraphWithLandmarks(gt_camera_poses, gt_landmark_positions, true, false,
                                                                 true, 0.005);
                             },
                             settings7, false, 1e-6, true});
    }

    // Scenario 8: Relative orientation alignment factors
    {
        OptimizerSettings settings8;
        settings8.method = OptimizerMethod::GaussNewton;
        settings8.verbose = true;
        scenarios.push_back({"Full optimization with relative orientation alignment factors",
                             []() {
                                 std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses{
                                     {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0, 1.0, 0.0},
                                     {0.0, 0.0, 0.0, 0.0, 0.0, 1.0}, {0.0, 0.0, 0.0, 0.5, 0.5, 0.0},
                                     {0.0, 0.0, 0.0, 0.0, 0.5, 0.5}, {0.0, 0.0, 0.0, 0.5, 0.0, 0.5}};
                                 Eigen::Vector3d gt_rot_IC{0.1, 0.2, 0.3};
                                 return CreateGraphWithPoseBetweenFactors(gt_camera_poses, gt_rot_IC, true, 0.04);
                             },
                             settings8, false, 1e-6, false});
    }

    // Scenario 9: BearingProjectionFactor2D basic test
    {
        OptimizerSettings settings9;
        settings9.method = OptimizerMethod::GaussNewton;
        settings9.verbose = true;
        scenarios.push_back({"Full optimization with BearingProjectionFactor2D",
                             []() {
                                 std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                                 std::vector<Eigen::Vector3d> gt_landmark_positions;
                                 CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
                                 return CreateGraphWithBearingProjection2D(gt_camera_poses, gt_landmark_positions, true,
                                                                           false, true);
                             },
                             settings9, false, 1e-6, true});
    }

    // Scenario 10: BearingProjectionFactor2D with prior factors
    {
        OptimizerSettings settings10;
        settings10.method = OptimizerMethod::GaussNewton;
        settings10.verbose = true;
        scenarios.push_back({"Full optimization with BearingProjectionFactor2D and prior factors",
                             []() {
                                 std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                                 std::vector<Eigen::Vector3d> gt_landmark_positions;
                                 CreatePlanarScenario(gt_camera_poses, gt_landmark_positions);
                                 return CreateGraphWithBearingProjection2D(gt_camera_poses, gt_landmark_positions, true,
                                                                           false, true, 0.005);
                             },
                             settings10, false, 1e-6, true});
    }

    // ===== FAILURE CASES: Test that optimizer correctly detects ill-conditioned problems =====

    // Scenario 11: Landmarks without priors - should FAIL
    {
        OptimizerSettings settings11;
        settings11.method = OptimizerMethod::GaussNewton;
        settings11.verbose = true;
        scenarios.push_back({
            "FAILURE TEST: Landmarks without priors (expect ill-conditioned)",
            []() {
                std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                std::vector<Eigen::Vector3d> gt_landmark_positions;
                CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
                return CreateGraphWithLandmarks(gt_camera_poses, gt_landmark_positions, true, false, false);
            },
            settings11, false, 1e-6, true, true // expect_failure = true
        });
    }

    // Scenario 12: Inverse range without priors - should FAIL
    {
        OptimizerSettings settings12;
        settings12.method = OptimizerMethod::GaussNewton;
        settings12.verbose = true;
        scenarios.push_back({
            "FAILURE TEST: Inverse range without priors (expect ill-conditioned)",
            []() {
                std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
                std::vector<Eigen::Vector3d> gt_landmark_positions;
                CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
                return CreateGraphWithInverseRangeVariables(gt_camera_poses, gt_landmark_positions, true, false, false);
            },
            settings12, false, 1e-6, true, true // expect_failure = true
        });
    }

    // Scenario 13: Plane fitting
    {
        OptimizerSettings settings13;
        settings13.method = OptimizerMethod::LevenbergMarquardt;
        settings13.verbose = true;
        scenarios.push_back(
            {"Plane fitting with 6 points",
             []() {
                 FactorGraph graph;
                 int var_id = 0;
                 int factor_id = 0;

                 // Ground truth plane: z = 5 (normal = [0, 0, 1], distance = -5)

                 // Create 6 points on the plane with small noise
                 std::vector<Eigen::Vector3d> point_positions = {{0.0, 0.0, 5.0},   {1.0, 0.0, 5.01},  {0.0, 1.0, 4.99},
                                                                 {-1.0, 0.0, 5.02}, {0.0, -1.0, 4.98}, {0.5, 0.5, 5.0}};

                 // Create point variables (held constant - these are our measurements)
                 std::vector<std::shared_ptr<PositionVariable>> points;
                 for (const auto& pos : point_positions) {
                     auto point = std::make_shared<PositionVariable>(var_id++, pos);
                     point->set_constant(true);
                     points.push_back(point);
                     graph.add_variable(point);
                 }

                 // Create plane variable with incorrect initial guess
                 Eigen::Vector3d initial_normal(0.1, 0.1, 1.0); // Slightly wrong orientation
                 double initial_distance = -4.5;                // Slightly wrong distance
                 auto plane = std::make_shared<PlaneVariable>(var_id++, initial_normal, initial_distance);
                 graph.add_variable(plane);

                 // Add plane factors connecting each point to the plane
                 double sigma = 0.1;
                 for (auto& point : points) {
                     auto factor = std::make_shared<PlaneFactor>(factor_id++, point, plane, sigma);
                     graph.add_factor(factor);
                 }

                 return graph;
             },
             settings13, true, 1e-6, true});
    }

    // Scenario 14: Plane fitting with prior
    {
        OptimizerSettings settings14;
        settings14.method = OptimizerMethod::LevenbergMarquardt;
        settings14.verbose = true;
        scenarios.push_back(
            {"Plane fitting with points and prior constraint",
             []() {
                 FactorGraph graph;
                 int var_id = 0;
                 int factor_id = 0;

                 // Ground truth plane: approximately z = 5
                 // Create 4 points with more noise this time
                 std::vector<Eigen::Vector3d> point_positions = {
                     {0.0, 0.0, 5.1}, {1.0, 0.0, 4.9}, {0.0, 1.0, 5.05}, {-1.0, -1.0, 4.95}};

                 // Create point variables (held constant)
                 std::vector<std::shared_ptr<PositionVariable>> points;
                 for (const auto& pos : point_positions) {
                     auto point = std::make_shared<PositionVariable>(var_id++, pos);
                     point->set_constant(true);
                     points.push_back(point);
                     graph.add_variable(point);
                 }

                 // Create plane variable with poor initial guess
                 Eigen::Vector3d initial_normal(0.3, 0.2, 1.0);
                 double initial_distance = -4.0;
                 auto plane = std::make_shared<PlaneVariable>(var_id++, initial_normal, initial_distance);
                 graph.add_variable(plane);

                 // Add plane factors connecting each point to the plane
                 double point_sigma = 0.2;
                 for (auto& point : points) {
                     auto factor = std::make_shared<PlaneFactor>(factor_id++, point, plane, point_sigma);
                     graph.add_factor(factor);
                 }

                 // Add prior constraint to help constrain the solution
                 Eigen::Vector3d prior_normal(0.0, 0.0, 1.0);
                 double prior_distance = -5.0;
                 double normal_sigma = 0.5;   // Relatively weak prior on orientation
                 double distance_sigma = 1.0; // Weak prior on distance
                 auto prior_factor = std::make_shared<PlanePriorFactor>(factor_id++, plane, prior_normal,
                                                                        prior_distance, normal_sigma, distance_sigma);
                 graph.add_factor(prior_factor);

                 return graph;
             },
             settings14, true, 1e-6, true});
    }

    // Scenario 15: Plane fitting with distance scaling
    {
        OptimizerSettings settings15;
        settings15.method = OptimizerMethod::LevenbergMarquardt;
        settings15.verbose = true;
        scenarios.push_back(
            {"Plane fitting with distance scaling enabled",
             []() {
                 FactorGraph graph;
                 int var_id = 0;
                 int factor_id = 0;

                 // Ground truth plane: z = 5 (normal = [0, 0, 1], distance = -5)
                 // Create points at varying distances from a scaling origin
                 std::vector<Eigen::Vector3d> point_positions = {
                     {0.0, 0.0, 5.0},   // close to origin
                     {2.0, 0.0, 5.01},  // medium distance
                     {0.0, 3.0, 4.99},  // medium distance
                     {-4.0, 0.0, 5.02}, // far from origin
                     {0.0, -5.0, 4.98}, // very far from origin
                     {1.0, 1.0, 5.0}    // close to origin
                 };

                 // Create point variables (held constant - these are our measurements)
                 std::vector<std::shared_ptr<PositionVariable>> points;
                 for (const auto& pos : point_positions) {
                     auto point = std::make_shared<PositionVariable>(var_id++, pos);
                     point->set_constant(true);
                     points.push_back(point);
                     graph.add_variable(point);
                 }

                 // Create plane variable with incorrect initial guess
                 Eigen::Vector3d initial_normal(0.1, 0.1, 1.0);
                 double initial_distance = -4.5;
                 auto plane = std::make_shared<PlaneVariable>(var_id++, initial_normal, initial_distance);
                 graph.add_variable(plane);

                 // Add plane factors with distance scaling
                 // Points farther from origin will have less weight
                 double sigma = 0.1;
                 bool do_distance_scaling = true;
                 double dist_scaling_r0 = 3.0;                   // characteristic scaling distance
                 Eigen::Vector3d dist_scaling_p0(0.0, 0.0, 5.0); // scaling origin on the plane

                 for (auto& point : points) {
                     auto factor = std::make_shared<PlaneFactor>(factor_id++, point, plane, sigma,
                                                                 do_distance_scaling, dist_scaling_r0, dist_scaling_p0);
                     graph.add_factor(factor);
                 }

                 return graph;
             },
             settings15, true, 1e-6, true});
    }

    // Scenario 16: 2D SLAM with poses, landmarks, priors, and bearing observations
    {
        OptimizerSettings settings16;
        settings16.method = OptimizerMethod::LevenbergMarquardt;
        settings16.verbose = true;
        settings16.max_num_iterations = 50;
        scenarios.push_back({"2D SLAM with poses, landmarks, and bearing observations",
                             []() {
                                 FactorGraph graph;
                                 int var_id = 0;
                                 int factor_id = 0;

                                 // Ground truth: 3 poses in a triangular configuration
                                 // Pose 0: origin, facing east (0 radians)
                                 // Pose 1: east of origin, facing north (π/2 radians)
                                 // Pose 2: north of origin, facing west (π radians)
                                 std::vector<Eigen::Vector3d> gt_poses = {{0.0, 0.0, 0.0}, // x, y, theta
                                                                          {3.0, 0.0, PI / 2},
                                                                          {1.5, 2.5, PI}};

                                 // Ground truth: 4 landmarks forming a square in the middle
                                 std::vector<Eigen::Vector2d> gt_landmarks = {
                                     {1.0, 1.0}, // Landmark 0
                                     {2.0, 1.0}, // Landmark 1
                                     {2.0, 2.0}, // Landmark 2
                                     {1.0, 2.0}  // Landmark 3
                                 };

                                 // Create pose variables with noisy initial guesses
                                 std::vector<std::shared_ptr<Pose2DVariable>> poses;
                                 for (size_t i = 0; i < gt_poses.size(); ++i) {
                                     // Add noise to initial guess
                                     Eigen::Vector3d noisy_pose = gt_poses[i];
                                     noisy_pose(0) += 0.2 * (i == 0 ? 0.1 : 0.3);   // x noise
                                     noisy_pose(1) += 0.15 * (i == 1 ? -0.2 : 0.2); // y noise
                                     noisy_pose(2) += 0.1 * (i == 2 ? 0.15 : -0.1); // theta noise

                                     auto pose = std::make_shared<Pose2DVariable>(var_id++, noisy_pose);
                                     poses.push_back(pose);
                                     graph.add_variable(pose);
                                 }

                                 // Create landmark variables with noisy initial guesses
                                 std::vector<std::shared_ptr<GenericVariable>> landmarks;
                                 for (size_t i = 0; i < gt_landmarks.size(); ++i) {
                                     // Add noise to initial guess
                                     Eigen::Vector2d noisy_landmark = gt_landmarks[i];
                                     noisy_landmark(0) += 0.1 * (i % 2 == 0 ? 0.2 : -0.15);
                                     noisy_landmark(1) += 0.1 * (i / 2 == 0 ? -0.1 : 0.2);

                                     auto landmark = std::make_shared<GenericVariable>(var_id++, noisy_landmark);
                                     landmarks.push_back(landmark);
                                     graph.add_variable(landmark);
                                 }

                                 // Add pose priors (all poses have priors based on ground truth)
                                 double pose_position_sigma = 0.5;
                                 double pose_angle_sigma = 0.2;
                                 for (size_t i = 0; i < poses.size(); ++i) {
                                     auto pose_prior =
                                         std::make_shared<Pose2DPriorFactor>(factor_id++, poses[i], gt_poses[i],
                                                                             pose_position_sigma, pose_angle_sigma);
                                     graph.add_factor(pose_prior);
                                 }

                                 // Add landmark priors (weaker priors)
                                 double landmark_sigma = 1.0;
                                 for (size_t i = 0; i < landmarks.size(); ++i) {
                                     auto landmark_prior = std::make_shared<GenericPriorFactor>(
                                         factor_id++, landmarks[i], gt_landmarks[i], landmark_sigma);
                                     graph.add_factor(landmark_prior);
                                 }

                                 // Add bearing observations from poses to landmarks
                                 // Compute ground truth bearing angles and add observations
                                 double bearing_sigma = 0.05; // radians

                                 // Pose 0 can see landmarks 0, 1, 3
                                 std::vector<std::pair<int, int>> observations = {
                                     {0, 0}, {0, 1}, {0, 3}, // Pose 0 sees landmarks 0, 1, 3
                                     {1, 0}, {1, 1}, {1, 2}, // Pose 1 sees landmarks 0, 1, 2
                                     {2, 1}, {2, 2}, {2, 3}  // Pose 2 sees landmarks 1, 2, 3
                                 };

                                 for (const auto& obs : observations) {
                                     int pose_idx = obs.first;
                                     int landmark_idx = obs.second;

                                     // Compute ground truth bearing angle
                                     Eigen::Vector2d pose_pos = gt_poses[pose_idx].head<2>();
                                     double pose_theta = gt_poses[pose_idx](2);
                                     Eigen::Vector2d landmark_pos = gt_landmarks[landmark_idx];

                                     // Delta in world frame
                                     Eigen::Vector2d delta_world = landmark_pos - pose_pos;

                                     // Rotate to pose frame
                                     double c = std::cos(pose_theta);
                                     double s = std::sin(pose_theta);
                                     Eigen::Matrix2d R_T;
                                     R_T << c, s, -s, c;
                                     Eigen::Vector2d delta_local = R_T * delta_world;

                                     // Compute bearing angle in pose frame
                                     double bearing_angle = std::atan2(delta_local(1), delta_local(0));

                                     // Create bearing observation factor
                                     auto bearing_factor = std::make_shared<BearingObservationFactor2D>(
                                         factor_id++, poses[pose_idx], landmarks[landmark_idx],
                                         bearing_angle, bearing_sigma);
                                     graph.add_factor(bearing_factor);
                                 }

                                 // Add between factors connecting consecutive poses
                                 double between_position_sigma = 0.1;
                                 double between_angle_sigma = 0.05;
                                 for (size_t i = 0; i < poses.size() - 1; ++i) {
                                     // Compute ground truth relative pose
                                     Eigen::Vector3d relative_pose;
                                     relative_pose.head<2>() = gt_poses[i + 1].head<2>() - gt_poses[i].head<2>();
                                     relative_pose(2) = gt_poses[i + 1](2) - gt_poses[i](2);

                                     auto measured_between = std::make_shared<GenericVariable>(var_id++, relative_pose);
                                     measured_between->set_constant(true);
                                     graph.add_variable(measured_between);

                                     auto between_factor = std::make_shared<Pose2DBetweenFactor>(
                                         factor_id++, poses[i], poses[i + 1], measured_between,
                                         between_position_sigma, between_angle_sigma);
                                     graph.add_factor(between_factor);
                                 }

                                 return graph;
                             },
                             settings16, true, 1e-6, true});
    }

    // Scenario 17: 2D SLAM with poses, landmarks, and range-bearing observations
    {
        OptimizerSettings settings17;
        settings17.method = OptimizerMethod::LevenbergMarquardt;
        settings17.verbose = true;
        settings17.max_num_iterations = 50;
        scenarios.push_back(
            {"2D SLAM with poses, landmarks, and range-bearing observations",
             []() {
                 FactorGraph graph;
                 int var_id = 0;
                 int factor_id = 0;

                 // Ground truth: 3 poses in a triangular configuration
                 // Pose 0: origin, facing east (0 radians)
                 // Pose 1: east of origin, facing north (π/2 radians)
                 // Pose 2: north of origin, facing west (π radians)
                 std::vector<Eigen::Vector3d> gt_poses = {{0.0, 0.0, 0.0}, // x, y, theta
                                                          {3.0, 0.0, PI / 2},
                                                          {1.5, 2.5, PI}};

                 // Ground truth: 4 landmarks forming a square in the middle
                 std::vector<Eigen::Vector2d> gt_landmarks = {
                     {1.0, 1.0}, // Landmark 0
                     {2.0, 1.0}, // Landmark 1
                     {2.0, 2.0}, // Landmark 2
                     {1.0, 2.0}  // Landmark 3
                 };

                 // Create pose variables with noisy initial guesses
                 std::vector<std::shared_ptr<Pose2DVariable>> poses;
                 for (size_t i = 0; i < gt_poses.size(); ++i) {
                     // Add noise to initial guess
                     Eigen::Vector3d noisy_pose = gt_poses[i];
                     noisy_pose(0) += 0.2 * (i == 0 ? 0.1 : 0.3);   // x noise
                     noisy_pose(1) += 0.15 * (i == 1 ? -0.2 : 0.2); // y noise
                     noisy_pose(2) += 0.1 * (i == 2 ? 0.15 : -0.1); // theta noise

                     auto pose = std::make_shared<Pose2DVariable>(var_id++, noisy_pose);
                     poses.push_back(pose);
                     graph.add_variable(pose);
                 }

                 // Create landmark variables with noisy initial guesses
                 std::vector<std::shared_ptr<GenericVariable>> landmarks;
                 for (size_t i = 0; i < gt_landmarks.size(); ++i) {
                     // Add noise to initial guess
                     Eigen::Vector2d noisy_landmark = gt_landmarks[i];
                     noisy_landmark(0) += 0.1 * (i % 2 == 0 ? 0.2 : -0.15);
                     noisy_landmark(1) += 0.1 * (i / 2 == 0 ? -0.1 : 0.2);

                     auto landmark = std::make_shared<GenericVariable>(var_id++, noisy_landmark);
                     landmarks.push_back(landmark);
                     graph.add_variable(landmark);
                 }

                 // Add pose priors (all poses have priors based on ground truth)
                 double pose_position_sigma = 0.5;
                 double pose_angle_sigma = 0.2;
                 for (size_t i = 0; i < poses.size(); ++i) {
                     auto pose_prior = std::make_shared<Pose2DPriorFactor>(factor_id++, poses[i], gt_poses[i],
                                                                           pose_position_sigma, pose_angle_sigma);
                     graph.add_factor(pose_prior);
                 }

                 // Add landmark priors (weaker priors)
                 double landmark_sigma = 1.0;
                 for (size_t i = 0; i < landmarks.size(); ++i) {
                     auto landmark_prior = std::make_shared<GenericPriorFactor>(factor_id++, landmarks[i],
                                                                                gt_landmarks[i], landmark_sigma);
                     graph.add_factor(landmark_prior);
                 }

                 // Add range-bearing observations from poses to landmarks
                 // Compute ground truth range and bearing angles and add observations
                 double range_sigma = 0.1;    // meters
                 double bearing_sigma = 0.05; // radians

                 // Pose 0 can see landmarks 0, 1, 3
                 std::vector<std::pair<int, int>> observations = {
                     {0, 0}, {0, 1}, {0, 3}, // Pose 0 sees landmarks 0, 1, 3
                     {1, 0}, {1, 1}, {1, 2}, // Pose 1 sees landmarks 0, 1, 2
                     {2, 1}, {2, 2}, {2, 3}  // Pose 2 sees landmarks 1, 2, 3
                 };

                 for (const auto& obs : observations) {
                     int pose_idx = obs.first;
                     int landmark_idx = obs.second;

                     // Compute ground truth range and bearing
                     Eigen::Vector2d pose_pos = gt_poses[pose_idx].head<2>();
                     double pose_theta = gt_poses[pose_idx](2);
                     Eigen::Vector2d landmark_pos = gt_landmarks[landmark_idx];

                     // Delta in world frame
                     Eigen::Vector2d delta_world = landmark_pos - pose_pos;

                     // Rotate to pose frame
                     double c = std::cos(pose_theta);
                     double s = std::sin(pose_theta);
                     Eigen::Matrix2d R_T;
                     R_T << c, s, -s, c;
                     Eigen::Vector2d delta_local = R_T * delta_world;

                     // Compute range and bearing in pose frame
                     double range = delta_local.norm();
                     double bearing_angle = std::atan2(delta_local(1), delta_local(0));

                     // Create range-bearing observation factor
                     auto rb_factor = std::make_shared<RangeBearingFactor2D>(factor_id++, poses[pose_idx],
                                                                             landmarks[landmark_idx], range,
                                                                             bearing_angle, range_sigma, bearing_sigma);
                     graph.add_factor(rb_factor);
                 }

                 // Add between factors connecting consecutive poses
                 double between_position_sigma = 0.1;
                 double between_angle_sigma = 0.05;
                 for (size_t i = 0; i < poses.size() - 1; ++i) {
                     // Compute ground truth relative pose
                     Eigen::Vector3d relative_pose;
                     relative_pose.head<2>() = gt_poses[i + 1].head<2>() - gt_poses[i].head<2>();
                     relative_pose(2) = gt_poses[i + 1](2) - gt_poses[i](2);

                     auto measured_between = std::make_shared<GenericVariable>(var_id++, relative_pose);
                     measured_between->set_constant(true);
                     graph.add_variable(measured_between);

                     auto between_factor = std::make_shared<Pose2DBetweenFactor>(
                         factor_id++, poses[i], poses[i + 1], measured_between,
                         between_position_sigma, between_angle_sigma);
                     graph.add_factor(between_factor);
                 }

                 return graph;
             },
             settings17, true, 1e-6, true});
    }

    // Scenario 18: Coordinate transform estimation with noisy keypoint correspondences
    {
        OptimizerSettings settings18;
        settings18.method = OptimizerMethod::LevenbergMarquardt;
        settings18.verbose = true;
        settings18.max_num_iterations = 100;
        scenarios.push_back({"Coordinate transform estimation from noisy keypoint correspondences",
                             []() {
                                 FactorGraph graph;
                                 int var_id = 0;
                                 int factor_id = 0;

                                 // Ground truth transform parameters (Frame B to Frame A)
                                 // Non-trivial rotation: 30 degrees around Z, 20 degrees around Y, 10 degrees around X
                                 double roll = 10.0 * PI / 180.0;
                                 double pitch = 20.0 * PI / 180.0;
                                 double yaw = 30.0 * PI / 180.0;

                                 // Build rotation matrix using ZYX Euler angles
                                 Eigen::Matrix3d Rz, Ry, Rx;
                                 Rz << std::cos(yaw), -std::sin(yaw), 0, std::sin(yaw), std::cos(yaw), 0, 0, 0, 1;
                                 Ry << std::cos(pitch), 0, std::sin(pitch), 0, 1, 0, -std::sin(pitch), 0,
                                     std::cos(pitch);
                                 Rx << 1, 0, 0, 0, std::cos(roll), -std::sin(roll), 0, std::sin(roll), std::cos(roll);
                                 Eigen::Matrix3d gt_dcm_AB = Rz * Ry * Rx;

                                 // Ground truth translation (origin of frame B expressed in frame A)
                                 Eigen::Vector3d gt_B_origin_A(1.5, -0.8, 2.3);

                                 // Ground truth scale
                                 double gt_scale = 2.5;

                                 // Create ground truth keypoints in frame B (8 points forming a cube)
                                 std::vector<Eigen::Vector3d> gt_keypoints_B = {
                                     {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {1.0, 1.0, 0.0},
                                     {0.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}, {1.0, 1.0, 1.0}};

                                 // Transform keypoints from frame B to frame A using ground truth transform
                                 // vec_A = scale_AB * dcm_AB * vec_B + B_origin_A
                                 std::vector<Eigen::Vector3d> gt_keypoints_A;
                                 for (const auto& pt_B : gt_keypoints_B) {
                                     Eigen::Vector3d pt_A = gt_scale * gt_dcm_AB * pt_B + gt_B_origin_A;
                                     gt_keypoints_A.push_back(pt_A);
                                 }

                                 // Add Gaussian noise to keypoints (both frame A and frame B)
                                 std::random_device rd;
                                 std::mt19937 gen(42);                              // Fixed seed for reproducibility
                                 std::normal_distribution<double> noise(0.0, 0.05); // 5cm standard deviation

                                 std::vector<Eigen::Vector3d> noisy_keypoints_A;
                                 std::vector<Eigen::Vector3d> noisy_keypoints_B;

                                 for (size_t i = 0; i < gt_keypoints_A.size(); ++i) {
                                     Eigen::Vector3d noisy_A = gt_keypoints_A[i];
                                     Eigen::Vector3d noisy_B = gt_keypoints_B[i];

                                     for (int j = 0; j < 3; ++j) {
                                         noisy_A(j) += noise(gen);
                                         noisy_B(j) += noise(gen);
                                     }

                                     noisy_keypoints_A.push_back(noisy_A);
                                     noisy_keypoints_B.push_back(noisy_B);
                                 }

                                 // Create landmark variables for keypoints (held constant - these are measurements)
                                 std::vector<std::shared_ptr<PositionVariable>> landmarks_A;
                                 std::vector<std::shared_ptr<PositionVariable>> landmarks_B;

                                 for (size_t i = 0; i < noisy_keypoints_A.size(); ++i) {
                                     auto lm_A = std::make_shared<PositionVariable>(var_id++, noisy_keypoints_A[i]);
                                     lm_A->set_constant(true);
                                     landmarks_A.push_back(lm_A);
                                     graph.add_variable(lm_A);

                                     auto lm_B = std::make_shared<PositionVariable>(var_id++, noisy_keypoints_B[i]);
                                     lm_B->set_constant(true);
                                     landmarks_B.push_back(lm_B);
                                     graph.add_variable(lm_B);
                                 }

                                 // Create transform parameter variables with initial guesses (slightly wrong)
                                 // Rotation: start with identity rotation
                                 Eigen::Matrix3d initial_dcm = Eigen::Matrix3d::Identity();
                                 auto transform_AB = std::make_shared<SimilarityTransformVariable>(
                                     var_id++, Eigen::Vector3d::Zero(), initial_dcm, 1.0);
                                 graph.add_variable(transform_AB);

                                 // Add CoordinateTransformFactor for each keypoint correspondence
                                 double sigma = 0.1; // Match the noise level we added
                                 for (size_t i = 0; i < landmarks_A.size(); ++i) {
                                     auto transform_factor = std::make_shared<CoordinateTransformFactor>(
                                         factor_id++, transform_AB,
                                         landmarks_A[i], landmarks_B[i], sigma);
                                     graph.add_factor(transform_factor);
                                 }

                                 return graph;
                             },
                             settings18, false, 1e-6, true});
    }

    // Run all scenarios
    int passed = 0;
    int total = scenarios.size();

    for (size_t i = 0; i < scenarios.size(); ++i) {
        const auto& scenario = scenarios[i];

        std::cout << "\n=== [" << (i + 1) << "/" << total << "] " << scenario.name << " ===" << std::endl;

        try {
            auto graph = scenario.create_graph();

            auto result =
                run_optimization_test(graph, scenario.settings, scenario.should_run_jacobian_test,
                                      scenario.jacobian_tolerance, scenario.verbose_output, scenario.expect_failure);

            std::cout << "Initial residual norm: " << result.initial_norm << std::endl;
            std::cout << "Final residual norm: " << result.final_norm << std::endl;

            // Special handling for calibration scenario
            if (scenario.name.find("relative orientation alignment") != std::string::npos) {
                // This would require returning the optimized graph from run_optimization_test
                // Simplified for now
                std::cout << "Calibration result validation skipped in consolidated test" << std::endl;
            }

            // For failure cases, we don't expect convergence
            if (!scenario.expect_failure) {
                REQUIRE(result.converged);
            }
            passed++;
            std::cout << "PASSED" << std::endl;

        } catch (const std::exception& e) {
            std::cout << "FAILED: " << e.what() << std::endl;
            throw; // Re-throw to fail the test
        }
    }

    std::cout << "\n=== FINAL SUMMARY ===" << std::endl;
    std::cout << "Scenarios passed: " << passed << "/" << total << std::endl;
    std::cout << "All integration tests completed successfully!" << std::endl;
}

TEST_CASE("CoordinateTransformFactor: Integration test with ground truth comparison")
{
    std::cout << "\n=== CoordinateTransformFactor Integration Test ===" << std::endl;

    FactorGraph graph;
    int var_id = 0;
    int factor_id = 0;

    // Ground truth transform parameters (Frame B to Frame A)
    // Non-trivial rotation: 45 degrees around Z, 30 degrees around Y, 15 degrees around X
    double gt_roll = 15.0 * PI / 180.0;
    double gt_pitch = 30.0 * PI / 180.0;
    double gt_yaw = 45.0 * PI / 180.0;

    // Build rotation matrix using ZYX Euler angles
    Eigen::Matrix3d Rz, Ry, Rx;
    Rz << std::cos(gt_yaw), -std::sin(gt_yaw), 0, std::sin(gt_yaw), std::cos(gt_yaw), 0, 0, 0, 1;
    Ry << std::cos(gt_pitch), 0, std::sin(gt_pitch), 0, 1, 0, -std::sin(gt_pitch), 0, std::cos(gt_pitch);
    Rx << 1, 0, 0, 0, std::cos(gt_roll), -std::sin(gt_roll), 0, std::sin(gt_roll), std::cos(gt_roll);
    Eigen::Matrix3d gt_dcm_AB = Rz * Ry * Rx;

    // Ground truth translation (origin of frame B expressed in frame A)
    Eigen::Vector3d gt_B_origin_A(2.5, -1.2, 3.7);

    // Ground truth scale
    double gt_scale = 3.0;

    std::cout << "Ground truth transform:" << std::endl;
    std::cout << "  Rotation (roll, pitch, yaw): " << gt_roll * 180.0 / PI << ", " << gt_pitch * 180.0 / PI << ", "
              << gt_yaw * 180.0 / PI << " degrees" << std::endl;
    std::cout << "  Translation B_origin_A: " << gt_B_origin_A.transpose() << std::endl;
    std::cout << "  Scale: " << gt_scale << std::endl;

    // Create ground truth keypoints in frame B (10 points forming a distributed cloud)
    std::vector<Eigen::Vector3d> gt_keypoints_B = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0},
                                                   {1.0, 1.0, 0.0}, {1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}, {1.0, 1.0, 1.0},
                                                   {0.5, 0.5, 0.5}, {0.3, 0.7, 0.2}};

    // Transform keypoints from frame B to frame A using ground truth transform
    // vec_A = scale_AB * dcm_AB * vec_B + B_origin_A
    std::vector<Eigen::Vector3d> gt_keypoints_A;
    for (const auto& pt_B : gt_keypoints_B) {
        Eigen::Vector3d pt_A = gt_scale * gt_dcm_AB * pt_B + gt_B_origin_A;
        gt_keypoints_A.push_back(pt_A);
    }

    // Add Gaussian noise to keypoints (both frame A and frame B)
    std::random_device rd;
    std::mt19937 gen(123);                             // Fixed seed for reproducibility
    std::normal_distribution<double> noise(0.0, 0.03); // 3cm standard deviation

    std::vector<Eigen::Vector3d> noisy_keypoints_A;
    std::vector<Eigen::Vector3d> noisy_keypoints_B;

    for (size_t i = 0; i < gt_keypoints_A.size(); ++i) {
        Eigen::Vector3d noisy_A = gt_keypoints_A[i];
        Eigen::Vector3d noisy_B = gt_keypoints_B[i];

        for (int j = 0; j < 3; ++j) {
            noisy_A(j) += noise(gen);
            noisy_B(j) += noise(gen);
        }

        noisy_keypoints_A.push_back(noisy_A);
        noisy_keypoints_B.push_back(noisy_B);
    }

    // Create landmark variables for keypoints (held constant - these are measurements)
    std::vector<std::shared_ptr<PositionVariable>> landmarks_A;
    std::vector<std::shared_ptr<PositionVariable>> landmarks_B;

    for (size_t i = 0; i < noisy_keypoints_A.size(); ++i) {
        auto lm_A = std::make_shared<PositionVariable>(var_id++, noisy_keypoints_A[i]);
        lm_A->set_constant(true);
        landmarks_A.push_back(lm_A);
        graph.add_variable(lm_A);

        auto lm_B = std::make_shared<PositionVariable>(var_id++, noisy_keypoints_B[i]);
        lm_B->set_constant(true);
        landmarks_B.push_back(lm_B);
        graph.add_variable(lm_B);
    }

    // Create 7-DOF SimilarityTransformVariable with identity/zero/unit initial guess
    auto transform_AB = std::make_shared<SimilarityTransformVariable>(
        var_id++, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity(), 1.0);
    graph.add_variable(transform_AB);

    std::cout << "\nInitial guesses:" << std::endl;
    std::cout << "  Rotation DCM:\n" << transform_AB->rotation() << std::endl;
    std::cout << "  Translation: " << transform_AB->translation().transpose() << std::endl;
    std::cout << "  Scale: " << transform_AB->scale() << std::endl;

    // Add CoordinateTransformFactor for each keypoint correspondence
    double sigma = 0.05; // Slightly larger than noise to account for uncertainty
    for (size_t i = 0; i < landmarks_A.size(); ++i) {
        auto transform_factor =
            std::make_shared<CoordinateTransformFactor>(factor_id++, transform_AB,
                                                        landmarks_A[i], landmarks_B[i], sigma);
        graph.add_factor(transform_factor);
    }

    // Finalize and optimize
    graph.finalize_structure();

    std::cout << "\nInitial residual norm: " << graph.compute_full_residual_vector().norm() << std::endl;

    // Create optimizer
    OptimizerSettings settings;
    settings.method = OptimizerMethod::LevenbergMarquardt;
    settings.verbose = true;
    settings.max_num_iterations = 100;
    settings.step_tolerance = 1e-8;
    settings.residual_tolerance = 1e-8;

    SparseOptimizer optimizer;
    optimizer.setup(std::make_shared<FactorGraph>(graph), settings);
    optimizer.optimize();

    // Check optimization succeeded
    REQUIRE(optimizer.current_stats_.status == OptimizerStatus::SUCCESS);
    REQUIRE(optimizer.current_stats_.valid == true);

    std::cout << "\nFinal residual norm: " << optimizer.current_stats_.residual_norm << std::endl;

    // Extract optimized transform parameters
    Eigen::Matrix3d est_dcm_AB = transform_AB->rotation();
    Eigen::Vector3d est_B_origin_A = transform_AB->translation();
    double est_scale = transform_AB->scale();

    std::cout << "\nOptimized transform:" << std::endl;
    std::cout << "  Rotation DCM:\n" << est_dcm_AB << std::endl;
    std::cout << "  Translation B_origin_A: " << est_B_origin_A.transpose() << std::endl;
    std::cout << "  Scale: " << est_scale << std::endl;

    // Compute errors
    // Rotation error: use Frobenius norm of difference
    double rotation_error = (est_dcm_AB - gt_dcm_AB).norm();

    // Translation error: Euclidean distance
    double translation_error = (est_B_origin_A - gt_B_origin_A).norm();

    // Scale error: absolute difference
    double scale_error = std::abs(est_scale - gt_scale);

    std::cout << "\nEstimation errors:" << std::endl;
    std::cout << "  Rotation error (Frobenius norm): " << rotation_error << std::endl;
    std::cout << "  Translation error (L2 norm): " << translation_error << std::endl;
    std::cout << "  Scale error (absolute): " << scale_error << std::endl;

    // Validate results - errors should be small given the noise level
    // With 3cm noise on keypoints, we expect sub-cm translation error and sub-degree rotation error
    REQUIRE(rotation_error < 0.1);    // DCM Frobenius norm < 0.1 corresponds to ~3 degrees
    REQUIRE(translation_error < 0.2); // Translation error < 20cm
    REQUIRE(scale_error < 0.1);       // Scale error < 0.1 (3% of gt_scale=3.0)

    std::cout << "\n=== Test PASSED ===" << std::endl;
}

TEST_CASE("Kinematics: irregular-dt trajectory smoothing", "[kinematics][integration]")
{
    // Irregular timestamps
    const std::vector<double> times = {0.0, 0.3, 0.8, 1.0, 1.7, 2.5, 3.0};
    const size_t N = times.size();

    SECTION("PositionKinematicState ballistic trajectory with known gravity")
    {
        const Eigen::Vector3d p0(0.0, 1.0, 2.0);
        const Eigen::Vector3d v0(4.0, -1.5, 12.0);
        const Eigen::Vector3d g(0.0, 0.0, -9.81);

        auto graph = std::make_shared<FactorGraph>();
        std::vector<PositionKinematicState> states;
        states.reserve(N);

        std::mt19937 rng(42);
        std::normal_distribution<double> noise(0.0, 0.05);

        for (size_t k = 0; k < N; ++k) {
            const double t_k = times[k];
            const Eigen::Vector3d p_gt = p0 + v0 * t_k + 0.5 * g * t_k * t_k;
            const Eigen::Vector3d p_meas = p_gt + Eigen::Vector3d(noise(rng), noise(rng), noise(rng));
            // Deliberately poor initial guesses
            auto s = PositionKinematicState::create(*graph, t_k, p_meas + Eigen::Vector3d(1.0, -1.0, 0.5),
                                                    Eigen::Vector3d::Zero(), g);
            graph->emplace_factor<GenericPriorFactor>(s.pos, p_meas, 0.05);
            states.push_back(s);
        }

        const auto sigmas = KinematicSigmas::from_accel_noise(0.05);
        for (size_t k = 1; k < N; ++k) {
            auto factors = connect_kinematics(*graph, states[k - 1], states[k], sigmas);
            REQUIRE(factors.size() == 2);
        }

        graph->finalize_structure();
        OptimizerSettings settings;
        settings.method = OptimizerMethod::GaussNewton;
        SparseOptimizer optimizer;
        optimizer.setup(graph, settings);
        optimizer.optimize();

        REQUIRE(optimizer.current_stats_.status == OptimizerStatus::SUCCESS);
        for (size_t k = 0; k < N; ++k) {
            const double t_k = times[k];
            const Eigen::Vector3d p_gt = p0 + v0 * t_k + 0.5 * g * t_k * t_k;
            const Eigen::Vector3d v_gt = v0 + g * t_k;
            REQUIRE((states[k].pos->pos_W() - p_gt).norm() < 0.12);
            REQUIRE((states[k].vel->value() - v_gt).norm() < 0.15);
        }
    }

    SECTION("PoseKinematicState ownship with velocity and gyro angular_velocity")
    {
        const Eigen::Vector3d p0(0.0, 0.0, 0.0);
        const Eigen::Vector3d v0(2.0, 0.5, -0.2);
        const Eigen::Vector3d accel(0.2, -0.1, 0.0);
        const Eigen::Vector3d omega_C(0.05, -0.1, 0.25);

        auto graph = std::make_shared<FactorGraph>();
        std::vector<PoseKinematicState> states;
        states.reserve(N);

        for (size_t k = 0; k < N; ++k) {
            const double t_k = times[k];
            const Eigen::Vector3d p_gt = p0 + v0 * t_k + 0.5 * accel * t_k * t_k;
            const Eigen::Matrix3d R_gt = ExpMapSO3(-omega_C * t_k);

            // Start away from ground truth
            auto s = PoseKinematicState::create(*graph, t_k, p_gt + Eigen::Vector3d(0.5, -0.4, 0.3),
                                                ExpMapSO3(Eigen::Vector3d(0.1, -0.1, 0.1)) * R_gt,
                                                Eigen::Vector3d::Zero(), accel, omega_C);
            // Anchor only endpoints + middle frame
            if (k == 0 || k == N / 2 || k == N - 1) {
                graph->emplace_factor<PosePositionPriorFactor>(s.pose, p_gt, 0.01);
                graph->emplace_factor<PoseOrientationPriorFactor>(s.pose, R_gt, 0.005);
            }
            states.push_back(s);
        }

        const auto sigmas = KinematicSigmas::from_accel_noise(0.02, 0.01);
        for (size_t k = 1; k < N; ++k) {
            auto factors = connect_kinematics(*graph, states[k - 1], states[k], sigmas);
            REQUIRE(factors.size() == 3);
        }

        graph->finalize_structure();
        OptimizerSettings settings;
        settings.method = OptimizerMethod::LevenbergMarquardt;
        SparseOptimizer optimizer;
        optimizer.setup(graph, settings);
        optimizer.optimize();

        REQUIRE(optimizer.current_stats_.status == OptimizerStatus::SUCCESS);
        for (size_t k = 0; k < N; ++k) {
            const double t_k = times[k];
            const Eigen::Vector3d p_gt = p0 + v0 * t_k + 0.5 * accel * t_k * t_k;
            const Eigen::Vector3d v_gt = v0 + accel * t_k;
            const Eigen::Matrix3d R_gt = ExpMapSO3(-omega_C * t_k);
            REQUIRE((states[k].pose->pos_W() - p_gt).norm() < 0.05);
            REQUIRE((states[k].vel->value() - v_gt).norm() < 0.05);
            REQUIRE(LogMapSO3(states[k].pose->dcm_CW() * R_gt.transpose()).norm() < 0.02);
        }
    }
}

TEST_CASE("Kinematics: Bearings-Only Target Tracking (BOTT) with maneuvering ownship", "[kinematics][integration]")
{
    // Target moves at constant velocity in 3D; ownship executes a 2-leg maneuver so range is observable.
    const Eigen::Vector3d target_p0(30.0, 10.0, 5.0);
    const Eigen::Vector3d target_vel(-1.5, 2.0, 0.3);

    const int N = 12;
    const double dt = 0.5;

    auto graph = std::make_shared<FactorGraph>();
    std::vector<std::shared_ptr<PoseVariable>> ownship_poses;
    std::vector<PositionKinematicState> target_states;

    for (int k = 0; k < N; ++k) {
        const double t_k = k * dt;

        // Ownship maneuvers across X/Y/Z to guarantee full 3D range observability
        Eigen::Vector3d own_pos;
        if (k < N / 2) {
            own_pos = Eigen::Vector3d(0.0, 3.0 * t_k, 0.5 * t_k);
        } else {
            const double t_turn = (N / 2) * dt;
            const double dt2 = t_k - t_turn;
            own_pos = Eigen::Vector3d(4.0 * dt2, 3.0 * t_turn - 1.5 * dt2, 0.5 * t_turn - 0.8 * dt2);
        }
        const Eigen::Matrix3d own_dcm_CW = ExpMapSO3(Eigen::Vector3d(0.05 * k, -0.04 * k, 0.03 * k));

        auto own_pose = graph->emplace_variable<PoseVariable>(own_pos, own_dcm_CW);
        own_pose->set_constant(true);
        ownship_poses.push_back(own_pose);

        const Eigen::Vector3d target_gt = target_p0 + target_vel * t_k;
        const Eigen::Vector3d bearing_C = (own_dcm_CW * (target_gt - own_pos)).normalized();

        // Initialize target ~40% too close with wrong initial velocity
        const Eigen::Vector3d bad_init_pos = own_pos + 0.6 * (target_gt - own_pos) + Eigen::Vector3d(1.0, -1.0, 0.5);
        auto target_s = PositionKinematicState::create(*graph, t_k, bad_init_pos, Eigen::Vector3d::Zero());
        target_states.push_back(target_s);

        graph->emplace_factor<BearingObservationFactor>(own_pose, target_s.pos, bearing_C, 0.002);
    }

    // Tight constant-velocity model on the target
    const auto sigmas = KinematicSigmas::from_accel_noise(1e-3);
    for (int k = 1; k < N; ++k) {
        connect_kinematics(*graph, target_states[k - 1], target_states[k], sigmas);
    }

    graph->finalize_structure();
    OptimizerSettings settings;
    settings.method = OptimizerMethod::LevenbergMarquardt;
    settings.max_num_iterations = 100;
    settings.step_tolerance = 1e-8;
    settings.residual_tolerance = 1e-10;

    SparseOptimizer optimizer;
    optimizer.setup(graph, settings);
    optimizer.optimize();

    REQUIRE(optimizer.current_stats_.status == OptimizerStatus::SUCCESS);
    for (int k = 0; k < N; ++k) {
        const double t_k = k * dt;
        const Eigen::Vector3d target_gt = target_p0 + target_vel * t_k;
        REQUIRE((target_states[k].pos->pos_W() - target_gt).norm() < 0.05);
        REQUIRE((target_states[k].vel->value() - target_vel).norm() < 0.05);
    }
}

TEST_CASE("Marginalization: linear chain matches full-batch posterior mean and covariance", "[marginalization]")
{
    // Build identical 4-state linear chain in two graphs: batch vs sliding-window marginalized.
    // x0 --(diff01)-- x1 --(diff12)-- x2 --(diff23)-- x3, with priors on x0 and x3 and a loop edge x0-x2.
    auto build_chain = [](std::vector<std::shared_ptr<PositionVariable>>& xs) {
        auto g = std::make_shared<FactorGraph>();
        xs.clear();
        for (int i = 0; i < 4; ++i) {
            xs.push_back(g->emplace_variable<PositionVariable>(Eigen::Vector3d(i * 1.1, -0.3 * i, 0.2 * i)));
        }
        g->emplace_factor<GenericPriorFactor>(xs[0], Eigen::Vector3d(0.0, 0.0, 0.0), 0.15);
        g->emplace_factor<GenericPriorFactor>(xs[3], Eigen::Vector3d(3.1, 0.2, -0.1), 0.25);
        g->emplace_factor<LinearDifferenceFactor>(xs[0], xs[1], Eigen::Vector3d(1.0, 0.1, 0.0), 0.2);
        g->emplace_factor<LinearDifferenceFactor>(xs[1], xs[2], Eigen::Vector3d(1.05, -0.05, 0.1), 0.18);
        g->emplace_factor<LinearDifferenceFactor>(xs[2], xs[3], Eigen::Vector3d(0.95, 0.15, -0.05), 0.22);
        // Add a non-adjacent link x0 -> x2 so boundary has >1 variable when x0 is marginalized
        g->emplace_factor<LinearDifferenceFactor>(xs[0], xs[2], Eigen::Vector3d(2.02, 0.04, 0.08), 0.3);
        return g;
    };

    OptimizerSettings settings;
    settings.method = OptimizerMethod::GaussNewton;
    settings.max_num_iterations = 50;
    settings.step_tolerance = 1e-12;
    settings.residual_tolerance = 1e-12;

    // 1. Full batch solve
    std::vector<std::shared_ptr<PositionVariable>> batch_xs;
    auto batch_graph = build_chain(batch_xs);
    batch_graph->finalize_structure();
    SparseOptimizer batch_opt;
    batch_opt.setup(batch_graph, settings);
    batch_opt.optimize();
    REQUIRE(batch_opt.current_stats_.status == OptimizerStatus::SUCCESS);
    batch_opt.prepare_to_estimate_covariances();

    bool ok_b2 = false, ok_b3 = false, ok_b23 = false;
    const Eigen::MatrixXd cov_b2 = batch_opt.estimate_covariance(batch_xs[2], ok_b2);
    const Eigen::MatrixXd cov_b3 = batch_opt.estimate_covariance(batch_xs[3], ok_b3);
    const Eigen::MatrixXd cov_b23 = batch_opt.estimate_covariance(batch_xs[2], batch_xs[3], ok_b23);
    REQUIRE(ok_b2);
    REQUIRE(ok_b3);
    REQUIRE(ok_b23);

    // 2. Sliding-window: marginalize x0, then marginalize x1 (verifying rollup into 1 prior!)
    std::vector<std::shared_ptr<PositionVariable>> sw_xs;
    auto sw_graph = build_chain(sw_xs);

    auto prior1 = sw_graph->marginalize_variables({sw_xs[0]->id()});
    REQUIRE(prior1 != nullptr);
    REQUIRE(prior1->type() == FactorType::marginalization_prior);
    REQUIRE(prior1->type_name() == "marginalization_prior");
    REQUIRE(sw_graph->get_variable(sw_xs[0]->id()) == nullptr);

    // Second marginalization should absorb prior1 and roll everything into ONE single MarginalizationPriorFactor
    auto prior2 = sw_graph->marginalize_variables({sw_xs[1]->id()});
    REQUIRE(prior2 != nullptr);
    REQUIRE(sw_graph->get_variable(sw_xs[1]->id()) == nullptr);
    int marg_count = 0;
    for (const auto& f : sw_graph->get_all_factors()) {
        if (f->type() == FactorType::marginalization_prior) {
            marg_count++;
        }
    }
    REQUIRE(marg_count == 1);

    sw_graph->finalize_structure();
    SparseOptimizer sw_opt;
    sw_opt.setup(sw_graph, settings);
    sw_opt.optimize();
    REQUIRE(sw_opt.current_stats_.status == OptimizerStatus::SUCCESS);
    sw_opt.prepare_to_estimate_covariances();

    // Posterior mean & covariance on {x2, x3} must match full batch identically
    REQUIRE((sw_xs[2]->pos_W() - batch_xs[2]->pos_W()).norm() < 1e-9);
    REQUIRE((sw_xs[3]->pos_W() - batch_xs[3]->pos_W()).norm() < 1e-9);

    bool ok_s2 = false, ok_s3 = false, ok_s23 = false;
    const Eigen::MatrixXd cov_s2 = sw_opt.estimate_covariance(sw_xs[2], ok_s2);
    const Eigen::MatrixXd cov_s3 = sw_opt.estimate_covariance(sw_xs[3], ok_s3);
    const Eigen::MatrixXd cov_s23 = sw_opt.estimate_covariance(sw_xs[2], sw_xs[3], ok_s23);
    REQUIRE(ok_s2);
    REQUIRE(ok_s3);
    REQUIRE(ok_s23);
    REQUIRE((cov_s2 - cov_b2).norm() < 1e-9);
    REQUIRE((cov_s3 - cov_b3).norm() < 1e-9);
    REQUIRE((cov_s23 - cov_b23).norm() < 1e-9);
}

TEST_CASE("Marginalization: nonlinear SE(3) + landmark sliding window and edge cases", "[marginalization]")
{
    // 3 camera poses observing 5 landmarks; pose 0 is anchored via PosePriorFactor.
    // After solving, marginalize pose 0 + exclusive landmark 0, verify Jacobian & covariance preservation,
    // then add pose 3 observing the remaining landmarks (with NO global anchor left except the marg prior!).
    auto graph = std::make_shared<FactorGraph>();

    const std::vector<Eigen::Vector3d> gt_positions = {
        {0.0, 0.0, 0.0},
        {2.0, 0.2, -0.1},
        {4.0, -0.2, 0.1},
        {6.0, 0.3, -0.15},
    };
    const std::vector<Eigen::Matrix3d> gt_dcms = {
        Eigen::Matrix3d::Identity(),
        ExpMapSO3(Eigen::Vector3d(0.02, -0.05, 0.01)),
        ExpMapSO3(Eigen::Vector3d(-0.03, 0.04, -0.02)),
        ExpMapSO3(Eigen::Vector3d(0.01, -0.03, 0.04)),
    };
    const std::vector<Eigen::Vector3d> gt_lms = {
        {-1.0,  1.2, 7.0}, // observed by poses 0 and 1, then marginalized with pose 0
        { 1.5, -1.8, 6.0},
        { 3.0,  2.2, 9.0},
        { 5.5, -1.5, 7.5},
        { 2.5,  0.3, 12.0},
        { 7.0,  1.6, 6.5},
        { 4.0, -2.5, 11.0},
    };

    std::vector<std::shared_ptr<PoseVariable>> poses;
    for (int i = 0; i < 3; ++i) {
        poses.push_back(graph->emplace_variable<PoseVariable>(
            gt_positions[i] + Eigen::Vector3d(0.05 * i, -0.03 * i, 0.02 * i),
            ExpMapSO3(Eigen::Vector3d(0.01 * i, -0.01 * i, 0.0)) * gt_dcms[i]));
    }
    std::vector<std::shared_ptr<PositionVariable>> lms;
    for (size_t j = 0; j < gt_lms.size(); ++j) {
        lms.push_back(graph->emplace_variable<PositionVariable>(
            gt_lms[j] + Eigen::Vector3d(0.08, -0.06, 0.1)));
    }

    // Anchor pose 0 with a 6-DOF prior and pose 0->1 relative pose between factor
    graph->emplace_factor<PosePriorFactor>(poses[0], gt_positions[0], gt_dcms[0], 0.05, 0.01);
    auto rel01 = graph->emplace_variable<PoseVariable>(gt_positions[1] - gt_positions[0],
                                                       gt_dcms[0] * gt_dcms[1].transpose());
    rel01->set_constant(true);
    graph->emplace_factor<PoseBetweenFactor>(poses[0], poses[1], rel01, 0.05, 0.01, false);

    auto add_obs = [&](int pi, size_t lj, bool with_kernel = false) {
        const Eigen::Vector3d b = (gt_dcms[pi] * (gt_lms[lj] - gt_positions[pi])).normalized();
        auto f = graph->emplace_factor<BearingObservationFactor>(poses[pi], lms[lj], b, 0.01);
        if (with_kernel) {
            f->set_kernel(std::make_shared<HuberKernel>(2.0));
        }
    };
    for (int i = 0; i < 3; ++i) {
        for (size_t j = 0; j < gt_lms.size(); ++j) {
            if (j == 0 && i == 2) continue; // lm 0 only seen by poses 0 and 1
            add_obs(i, j, /*with_kernel=*/(i == 0 && j == 1));
        }
    }

    OptimizerSettings settings;
    settings.method = OptimizerMethod::LevenbergMarquardt;
    settings.max_num_iterations = 80;
    settings.step_tolerance = 1e-10;
    settings.residual_tolerance = 1e-12;

    graph->finalize_structure();
    SparseOptimizer opt;
    opt.setup(graph, settings);
    opt.optimize();
    REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
    opt.prepare_to_estimate_covariances();

    bool cov_ok_before = false;
    const Eigen::MatrixXd cov_p1_before = opt.estimate_covariance(poses[1], cov_ok_before);
    REQUIRE(cov_ok_before);

    // Marginalize pose 0, rel01 (constant), and lm 0
    auto marg_prior = graph->marginalize_variables({poses[0]->id(), rel01->id(), lms[0]->id()});
    REQUIRE(marg_prior != nullptr);

    // Verify analytical Jacobians match numerical Jacobians at linearization point (dx == 0)
    std::vector<Eigen::MatrixXd> J_ana, J_num;
    marg_prior->compute_jacobians(J_ana);
    ComputeNumericalJacobians(*marg_prior, J_num, 1e-6);
    REQUIRE(J_ana.size() == J_num.size());
    for (size_t i = 0; i < J_ana.size(); ++i) {
        REQUIRE((J_ana[i] - J_num[i]).norm() < 1e-6);
    }

    // Posterior covariance on pose 1 at the linearization point must match pre-marginalization covariance!
    graph->finalize_structure();
    SparseOptimizer opt_after;
    opt_after.setup(graph, settings);
    opt_after.optimize();
    REQUIRE(opt_after.current_stats_.status == OptimizerStatus::SUCCESS);
    opt_after.prepare_to_estimate_covariances();
    bool cov_ok_after = false;
    const Eigen::MatrixXd cov_p1_after = opt_after.estimate_covariance(poses[1], cov_ok_after);
    REQUIRE(cov_ok_after);
    REQUIRE((cov_p1_after - cov_p1_before).norm() < 1e-6);

    // Slide window forward: add pose 3 observing remaining landmarks 1..4 (perturbed initial guess)
    auto pose3 = graph->emplace_variable<PoseVariable>(
        gt_positions[3] + Eigen::Vector3d(0.4, -0.3, 0.25),
        ExpMapSO3(Eigen::Vector3d(0.08, -0.06, 0.05)) * gt_dcms[3]);
    poses.push_back(pose3);
    for (size_t j = 1; j < gt_lms.size(); ++j) {
        add_obs(3, j);
    }

    graph->finalize_structure();
    SparseOptimizer opt_slide;
    opt_slide.setup(graph, settings);
    opt_slide.optimize();
    REQUIRE(opt_slide.current_stats_.status == OptimizerStatus::SUCCESS);
    REQUIRE((pose3->pos_W() - gt_positions[3]).norm() < 1e-3);
    REQUIRE(LogMapSO3(pose3->dcm_CW() * gt_dcms[3].transpose()).norm() < 1e-3);

    // Edge case: disconnected / isolated variable returns nullptr and removes cleanly
    auto isolated = graph->emplace_variable<PositionVariable>(Eigen::Vector3d(10.0, 20.0, 30.0));
    auto disabled_f = graph->emplace_factor<GenericPriorFactor>(isolated, Eigen::Vector3d(10.0, 20.0, 30.0), 1.0);
    disabled_f->set_enabled(false);
    auto none_prior = graph->marginalize_variables({isolated->id()});
    REQUIRE(none_prior == nullptr);
    REQUIRE(graph->get_variable(isolated->id()) == nullptr);
}

TEST_CASE("Marginalization: multi-step sliding-window SLAM filter stays bounded and tracks full-batch",
          "[marginalization][sliding_window]")
{
    // Simulate a 16-keyframe curved 3D corridor flight with a fixed window of 5 keyframes.
    // Only KF 0 (PosePriorFactor) and KF 0->1 (PoseBetweenFactor) are anchored at startup;
    // once KF 0 and KF 1 are marginalized out, all global gauge and scale observability is
    // carried purely by the rolling MarginalizationPriorFactor across 11 consecutive slides.
    constexpr int num_frames = 16;
    constexpr int window_size = 5;
    constexpr double bearing_sigma = 0.002;

    std::mt19937 rng(2026);
    std::normal_distribution<double> bearing_noise(0.0, bearing_sigma);
    std::normal_distribution<double> pos_perturb(0.0, 0.12);
    std::normal_distribution<double> rot_perturb(0.0, 0.02);

    // 1. Ground-truth curved 3D trajectory (moving along +X with smooth Y/Z curvature and yaw/pitch)
    std::vector<Eigen::Vector3d> gt_pos(num_frames);
    std::vector<Eigen::Matrix3d> gt_dcm(num_frames);
    for (int k = 0; k < num_frames; ++k) {
        const double x = 2.0 * k;
        const double y = 1.8 * std::sin(0.28 * k);
        const double z = 0.6 * std::cos(0.22 * k);
        gt_pos[k] = Eigen::Vector3d(x, y, z);
        const Eigen::Vector3d rot_vec(0.04 * std::sin(0.3 * k),
                                      -0.08 * std::cos(0.25 * k),
                                      0.06 * std::sin(0.2 * k));
        gt_dcm[k] = ExpMapSO3(rot_vec);
    }

    // 2. Ground-truth 3D landmarks spread along the corridor (each visible within +-4.5 m in X)
    struct TrueLandmark {
        Eigen::Vector3d pos;
        int first_seen = -1;
        int last_seen = -1;
    };
    std::vector<TrueLandmark> gt_lms;
    std::uniform_real_distribution<double> rand_y(-5.5, 5.5);
    std::uniform_real_distribution<double> rand_z(5.0, 12.0);
    for (int k = 0; k < num_frames; ++k) {
        for (int j = 0; j < 4; ++j) {
            TrueLandmark lm;
            lm.pos = Eigen::Vector3d(2.0 * k + 0.5 * j - 0.5, rand_y(rng), rand_z(rng));
            gt_lms.push_back(lm);
        }
    }

    // Pre-generate identical noisy bearing measurements for both full-batch and sliding-window runs
    struct Obs {
        int kf;
        int lm_idx;
        Eigen::Vector3d bearing_C;
    };
    std::vector<std::vector<Obs>> frame_obs(num_frames);
    for (size_t j = 0; j < gt_lms.size(); ++j) {
        for (int k = 0; k < num_frames; ++k) {
            const Eigen::Vector3d p_C = gt_dcm[k] * (gt_lms[j].pos - gt_pos[k]);
            if (p_C.z() > 2.0 && std::abs(gt_lms[j].pos.x() - gt_pos[k].x()) <= 4.5) {
                Eigen::Vector3d b = p_C.normalized();
                b += Eigen::Vector3d(bearing_noise(rng), bearing_noise(rng), bearing_noise(rng));
                b.normalize();
                frame_obs[k].push_back(Obs{k, static_cast<int>(j), b});
                if (gt_lms[j].first_seen < 0) gt_lms[j].first_seen = k;
                gt_lms[j].last_seen = k;
            }
        }
    }

    OptimizerSettings settings;
    settings.method = OptimizerMethod::LevenbergMarquardt;
    settings.max_num_iterations = 60;
    settings.step_tolerance = 1e-8;
    settings.residual_tolerance = 1e-10;

    // --- A) Full-batch reference solve ---
    auto batch_graph = std::make_shared<FactorGraph>();
    std::vector<std::shared_ptr<PoseVariable>> batch_poses(num_frames);
    std::vector<std::shared_ptr<PositionVariable>> batch_lms(gt_lms.size());
    for (int k = 0; k < num_frames; ++k) {
        batch_poses[k] = batch_graph->emplace_variable<PoseVariable>(
            gt_pos[k] + Eigen::Vector3d(pos_perturb(rng), pos_perturb(rng), pos_perturb(rng)),
            ExpMapSO3(Eigen::Vector3d(rot_perturb(rng), rot_perturb(rng), rot_perturb(rng))) * gt_dcm[k]);
    }
    batch_graph->emplace_factor<PosePriorFactor>(batch_poses[0], gt_pos[0], gt_dcm[0], 0.02, 0.005);
    auto batch_rel01 = batch_graph->emplace_variable<PoseVariable>(
        gt_pos[1] - gt_pos[0], gt_dcm[0] * gt_dcm[1].transpose());
    batch_rel01->set_constant(true);
    batch_graph->emplace_factor<PoseBetweenFactor>(batch_poses[0], batch_poses[1], batch_rel01, 0.02, 0.005, false);

    for (size_t j = 0; j < gt_lms.size(); ++j) {
        if (gt_lms[j].first_seen >= 0 && gt_lms[j].last_seen > gt_lms[j].first_seen) {
            batch_lms[j] = batch_graph->emplace_variable<PositionVariable>(
                gt_lms[j].pos + Eigen::Vector3d(pos_perturb(rng), pos_perturb(rng), pos_perturb(rng)));
        }
    }
    for (int k = 0; k < num_frames; ++k) {
        for (const auto& obs : frame_obs[k]) {
            if (batch_lms[obs.lm_idx]) {
                batch_graph->emplace_factor<BearingObservationFactor>(
                    batch_poses[k], batch_lms[obs.lm_idx], obs.bearing_C, bearing_sigma);
            }
        }
    }
    batch_graph->finalize_structure();
    SparseOptimizer batch_opt;
    batch_opt.setup(batch_graph, settings);
    batch_opt.optimize();
    REQUIRE(batch_opt.current_stats_.status == OptimizerStatus::SUCCESS);

    // --- B) Online sliding-window filter (window_size = 5, 11 consecutive marginalizations) ---
    auto sw_graph = std::make_shared<FactorGraph>();
    std::vector<std::pair<int, std::shared_ptr<PoseVariable>>> active_poses;
    std::unordered_map<int, std::shared_ptr<PositionVariable>> active_lms;
    std::unordered_map<int, std::vector<Obs>> pending_obs; // observations waiting for 2nd view
    std::shared_ptr<PoseVariable> sw_rel01;
    int marginalization_steps = 0;
    int max_active_vars = 0;

    for (int k = 0; k < num_frames; ++k) {
        // Initialize new pose from ground truth + perturbation (simulating odometry prediction)
        auto pose_k = sw_graph->emplace_variable<PoseVariable>(
            gt_pos[k] + Eigen::Vector3d(pos_perturb(rng), pos_perturb(rng), pos_perturb(rng)),
            ExpMapSO3(Eigen::Vector3d(rot_perturb(rng), rot_perturb(rng), rot_perturb(rng))) * gt_dcm[k]);
        active_poses.emplace_back(k, pose_k);

        if (k == 0) {
            sw_graph->emplace_factor<PosePriorFactor>(pose_k, gt_pos[0], gt_dcm[0], 0.02, 0.005);
        } else if (k == 1) {
            sw_rel01 = sw_graph->emplace_variable<PoseVariable>(
                gt_pos[1] - gt_pos[0], gt_dcm[0] * gt_dcm[1].transpose());
            sw_rel01->set_constant(true);
            sw_graph->emplace_factor<PoseBetweenFactor>(
                active_poses[0].second, pose_k, sw_rel01, 0.02, 0.005, false);
        }

        // Attach bearing factors for already-active landmarks, or promote pending landmarks on 2nd view
        for (const auto& obs : frame_obs[k]) {
            auto lm_it = active_lms.find(obs.lm_idx);
            if (lm_it != active_lms.end()) {
                sw_graph->emplace_factor<BearingObservationFactor>(pose_k, lm_it->second, obs.bearing_C, bearing_sigma);
            } else {
                auto& pend = pending_obs[obs.lm_idx];
                pend.push_back(obs);
                if (pend.size() >= 2) {
                    // Find earlier active pose for the first pending obs
                    std::shared_ptr<PoseVariable> first_pose = nullptr;
                    for (const auto& [pk_idx, pk_var] : active_poses) {
                        if (pk_idx == pend.front().kf) {
                            first_pose = pk_var;
                            break;
                        }
                    }
                    if (first_pose != nullptr) {
                        auto lm_var = sw_graph->emplace_variable<PositionVariable>(
                            gt_lms[obs.lm_idx].pos + Eigen::Vector3d(pos_perturb(rng), pos_perturb(rng), pos_perturb(rng)));
                        active_lms[obs.lm_idx] = lm_var;
                        sw_graph->emplace_factor<BearingObservationFactor>(
                            first_pose, lm_var, pend.front().bearing_C, bearing_sigma);
                        sw_graph->emplace_factor<BearingObservationFactor>(
                            pose_k, lm_var, obs.bearing_C, bearing_sigma);
                        pending_obs.erase(obs.lm_idx);
                    }
                }
            }
        }

        if (k >= 1) {
            sw_graph->finalize_structure();
            SparseOptimizer sw_opt;
            sw_opt.setup(sw_graph, settings);
            sw_opt.optimize();
            REQUIRE(sw_opt.current_stats_.status == OptimizerStatus::SUCCESS);
        }

        // Slide the window whenever we exceed window_size poses
        if (static_cast<int>(active_poses.size()) > window_size) {
            const int old_kf = active_poses.front().first;
            const auto old_pose = active_poses.front().second;
            active_poses.erase(active_poses.begin());

            std::vector<int> to_marginalize = {old_pose->id()};
            if (old_kf == 0 && sw_rel01 != nullptr) {
                to_marginalize.push_back(sw_rel01->id());
                sw_rel01.reset();
            }

            // Also marginalize any active landmark that is no longer seen after old_kf
            std::vector<int> retired_lms;
            for (const auto& [lm_idx, lm_var] : active_lms) {
                if (gt_lms[lm_idx].last_seen <= old_kf) {
                    to_marginalize.push_back(lm_var->id());
                    retired_lms.push_back(lm_idx);
                }
            }
            for (int lm_idx : retired_lms) {
                active_lms.erase(lm_idx);
            }

            auto prior = sw_graph->marginalize_variables(to_marginalize);
            REQUIRE(prior != nullptr);
            marginalization_steps++;

            // Verify sliding-window invariants at every step:
            // 1) At most ONE rolled-up MarginalizationPriorFactor exists
            int marg_factor_count = 0;
            for (const auto& f : sw_graph->get_all_factors()) {
                if (f->type() == FactorType::marginalization_prior) {
                    marg_factor_count++;
                }
            }
            REQUIRE(marg_factor_count == 1);
            // 2) Active pose window stays bounded at window_size
            REQUIRE(static_cast<int>(active_poses.size()) == window_size);
            max_active_vars = std::max(max_active_vars, sw_graph->num_variables());
        }
    }

    REQUIRE(marginalization_steps == num_frames - window_size);
    // Graph stayed dramatically smaller than the full batch graph
    REQUIRE(max_active_vars < batch_graph->num_variables());

    // Final window poses (KF 11..15 — well after KF 0 & KF 1 were marginalized out!)
    // must remain accurately anchored to ground truth and closely track the full-batch solution.
    for (const auto& [kf_idx, pose_var] : active_poses) {
        const double gt_pos_err = (pose_var->pos_W() - gt_pos[kf_idx]).norm();
        const double batch_gt_err = (batch_poses[kf_idx]->pos_W() - gt_pos[kf_idx]).norm();
        const double gt_rot_err = LogMapSO3(pose_var->dcm_CW() * gt_dcm[kf_idx].transpose()).norm();
        const double batch_pos_diff = (pose_var->pos_W() - batch_poses[kf_idx]->pos_W()).norm();
        INFO("KF " << kf_idx << ": sw_gt_err=" << gt_pos_err << "m, batch_gt_err=" << batch_gt_err
             << "m, sw_vs_batch=" << batch_pos_diff << "m, rot_err=" << gt_rot_err << "rad");
        // Over a 30 m noisy monocular flight with only a KF0/KF1 anchor, both full-batch and
        // sliding-window share small natural monocular drift, and sliding-window tracks full-batch closely.
        REQUIRE(gt_pos_err < 0.25);
        REQUIRE(gt_rot_err < 0.015);
        REQUIRE(batch_pos_diff < 0.01);
    }
}
