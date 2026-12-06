#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include "factorama/sparse_optimizer.hpp"
#include "factorama/factor_graph.hpp"
#include "factorama/kernels.hpp"
#include "factorama/bearing_observation_factor.hpp"
#include "factorama/generic_variable.hpp"
#include "factorama/generic_prior_factor.hpp"
#include "factorama/landmark_variable.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama_test/test_utils.hpp"

using namespace factorama;

constexpr double precision_tol = 1e-6;


TEST_CASE("SparseOptimizer finalizes an un-finalized graph", "[optimizer]")
{
    auto position = std::make_shared<GenericVariable>(1, Eigen::VectorXd::Zero(3));

    auto graph = std::make_shared<FactorGraph>();
    graph->add_variable(position);

    // Non-sequential factor IDs also exercise ID-keyed factor placement
    graph->add_factor(
        std::make_shared<GenericPriorFactor>(101, position.get(), Eigen::Vector3d(2.0, 1.0, 0.0), 0.5));
    graph->add_factor(
        std::make_shared<GenericPriorFactor>(202, position.get(), Eigen::Vector3d(2.2, 0.8, 0.1), 0.8));

    REQUIRE_FALSE(graph->is_structure_finalized());

    OptimizerSettings settings;
    settings.method = OptimizerMethod::GaussNewton;
    settings.max_num_iterations = 50;
    settings.step_tolerance = 1e-10;
    settings.residual_tolerance = 1e-10;

    SparseOptimizer optimizer;
    optimizer.setup(graph, settings);
    optimizer.optimize();

    REQUIRE(graph->is_structure_finalized());
    REQUIRE(optimizer.current_stats_.valid);
    REQUIRE(optimizer.current_stats_.residual_norm < optimizer.initial_stats_.residual_norm);

    // Optimum is the information-weighted average of the two priors
    const double w1 = 1.0 / (0.5 * 0.5);
    const double w2 = 1.0 / (0.8 * 0.8);
    const Eigen::Vector3d expected =
        (w1 * Eigen::Vector3d(2.0, 1.0, 0.0) + w2 * Eigen::Vector3d(2.2, 0.8, 0.1)) / (w1 + w2);
    REQUIRE(position->value().isApprox(expected, 1e-6));
}


TEST_CASE("SparseOptimizer basic GN convergence", "[optimizer]")
{
    // Step 1: Construct a factor graph (you’ll fill this in)
    auto graph = std::make_shared<FactorGraph>();

    float sparsity = 0.0f;
    std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
    std::vector<Eigen::Vector3d> gt_landmark_positions;
    CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
    *graph = CreateGraphWithLandmarks(gt_camera_poses, gt_landmark_positions, true, false, true, 0.04, 1.0 - sparsity);
    graph->finalize_structure();

    // Step 2: Configure optimizer settings
    OptimizerSettings settings;
    settings.method = OptimizerMethod::GaussNewton;
    settings.max_num_iterations = 10;
    settings.step_tolerance = 1e-8;
    settings.residual_tolerance = 1e-8;
    settings.learning_rate = 1.0;
    settings.verbose = true;

    // Step 3: Construct and run optimizer
    SparseOptimizer optimizer;
    optimizer.setup(graph, settings);
    optimizer.optimize();

    // Step 4: Validate result (fill in real expectations)
    graph->get_all_variables();

    // Ensure that the optimization went for at least 1 round
    CAPTURE(optimizer.current_stats_.valid);
    CAPTURE(optimizer.current_stats_.current_iteration);
    REQUIRE(optimizer.current_stats_.valid);
    REQUIRE(optimizer.current_stats_.current_iteration > 1);

    // Ensure that the residual decreased

    CAPTURE(optimizer.current_stats_.residual_norm);
    CAPTURE(optimizer.initial_stats_.residual_norm);
    REQUIRE(optimizer.current_stats_.residual_norm < optimizer.initial_stats_.residual_norm);
}


TEST_CASE("SparseOptimizer LM convergence", "[optimizer]")
{
    // Step 1: Construct a factor graph (you’ll fill this in)
    auto graph = std::make_shared<FactorGraph>();

    float sparsity = 0.0f;
    std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
    std::vector<Eigen::Vector3d> gt_landmark_positions;
    CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
    *graph = CreateGraphWithLandmarks(gt_camera_poses, gt_landmark_positions, true, false, true, 0.04, 1.0 - sparsity);
    graph->finalize_structure();

    // Step 2: Configure optimizer settings
    OptimizerSettings settings;
    settings.method = OptimizerMethod::LevenbergMarquardt;
    settings.max_num_iterations = 10;
    settings.step_tolerance = 1e-8;
    settings.residual_tolerance = 1e-8;
    settings.learning_rate = 1.0;
    settings.verbose = true;

    // Step 3: Construct and run optimizer
    SparseOptimizer optimizer;
    optimizer.setup(graph, settings);
    optimizer.optimize();

    // Step 4: Validate result (fill in real expectations)
    graph->get_all_variables();

    // Ensure that the optimization went for at least 1 round
    CAPTURE(optimizer.current_stats_.valid);
    CAPTURE(optimizer.current_stats_.current_iteration);
    REQUIRE(optimizer.current_stats_.valid);
    REQUIRE(optimizer.current_stats_.current_iteration > 1);

    // Ensure that the residual decreased

    CAPTURE(optimizer.current_stats_.residual_norm);
    CAPTURE(optimizer.initial_stats_.residual_norm);
    REQUIRE(optimizer.current_stats_.residual_norm < optimizer.initial_stats_.residual_norm);
}


TEST_CASE("SparseOptimizer reuses its pattern analysis between solves", "[optimizer][solver_cache]")
{
    auto graph = std::make_shared<FactorGraph>();

    std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
    std::vector<Eigen::Vector3d> gt_landmark_positions;
    CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
    *graph = CreateGraphWithLandmarks(gt_camera_poses, gt_landmark_positions, true, false, true, 0.04, 0.0);
    graph->finalize_structure();

    OptimizerSettings settings;
    settings.method = OptimizerMethod::GaussNewton;
    settings.max_num_iterations = 10;
    settings.step_tolerance = 1e-8;
    settings.residual_tolerance = 1e-8;

    SparseOptimizer optimizer;
    optimizer.setup(graph, settings);
    optimizer.optimize();

    REQUIRE(optimizer.current_stats_.valid);
    REQUIRE(optimizer.solver_cache().pattern_analysis_count() == 1);

    const int revision = graph->structure_revision();

    // Solving again with the same structure only repeats the numeric factorization
    optimizer.optimize();
    REQUIRE(optimizer.solver_cache().pattern_analysis_count() == 1);
    REQUIRE(optimizer.solver_cache().analyzed_revision() == revision);

    // Changing a variable value also leaves the structure alone
    auto landmark = graph->get_all_variables().back();
    landmark->apply_increment(Eigen::VectorXd::Constant(landmark->size(), 0.01));

    optimizer.optimize();
    REQUIRE(optimizer.solver_cache().pattern_analysis_count() == 1);
    REQUIRE(optimizer.solver_cache().analyzed_revision() == revision);
}


TEST_CASE("SparseOptimizer solves again after in-place edits", "[optimizer][edit]")
{
    auto graph = std::make_shared<FactorGraph>();

    std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
    std::vector<Eigen::Vector3d> gt_landmark_positions;
    CreatePlanarScenario(gt_camera_poses, gt_landmark_positions);
    *graph = CreateGraphWithLandmarks(gt_camera_poses, gt_landmark_positions, true, false, true, 0.04, 0.0);
    graph->finalize_structure();

    const int values_before_edits = graph->num_values();

    OptimizerSettings settings;
    settings.method = OptimizerMethod::LevenbergMarquardt;
    settings.max_num_iterations = 15;
    settings.step_tolerance = 1e-8;
    settings.residual_tolerance = 1e-8;

    SparseOptimizer optimizer;
    optimizer.setup(graph, settings);
    optimizer.optimize();

    REQUIRE(optimizer.current_stats_.valid);
    REQUIRE(optimizer.solver_cache().pattern_analysis_count() == 1);

    // Remove the last two landmarks (IDs 17 and 18) and every factor that uses them
    const std::vector<int> removed_landmark_ids = {17, 18};
    const int factors_before_edits = static_cast<int>(graph->get_all_factors().size());

    for (int variable_id : removed_landmark_ids) {
        graph->force_remove_variable(variable_id);
    }

    // 2 priors + 5 bearings for each removed landmark
    REQUIRE(static_cast<int>(graph->get_all_factors().size()) == factors_before_edits - 12);

    // Add one new landmark with a prior and one bearing from each pose
    const Eigen::Vector3d new_landmark_truth(15.0, 0.0, 0.0);
    auto new_landmark = std::make_shared<LandmarkVariable>(100, Eigen::Vector3d(15.0, 1.0, 1.0));
    graph->add_variable(new_landmark);
    graph->add_factor(
        std::make_shared<GenericPriorFactor>(200, new_landmark.get(), new_landmark_truth, 0.04));

    int bearing_id = 300;
    for (int pose_id : {0, 2, 4, 6, 8}) {
        auto pose = dynamic_cast<PoseVariable*>(graph->get_variable(pose_id));
        REQUIRE(pose != nullptr);

        const Eigen::Vector3d p_C = pose->dcm_CW() * (new_landmark_truth - pose->pos_W());
        graph->add_factor(std::make_shared<BearingObservationFactor>(bearing_id++, pose, new_landmark.get(),
                                                                     p_C.normalized(), 0.004));
    }

    const int revision_before_finalize = graph->structure_revision();
    graph->finalize_structure();

    REQUIRE(graph->structure_revision() == revision_before_finalize + 1);
    REQUIRE(graph->num_values() == values_before_edits - 6 + 3);

    // The new landmark starts away from its measurements, so this solve has work to do
    optimizer.optimize();

    REQUIRE(optimizer.current_stats_.valid);
    REQUIRE(optimizer.solver_cache().pattern_analysis_count() == 2);
    REQUIRE(optimizer.solver_cache().analyzed_revision() == graph->structure_revision());
    REQUIRE(optimizer.current_stats_.residual_norm < optimizer.initial_stats_.residual_norm);
}


TEST_CASE("Huber kernel limits the influence of an outlier", "[optimizer][kernel]")
{
    auto make_graph = [](std::shared_ptr<Factor>& outlier_factor) {
        auto graph = std::make_shared<FactorGraph>();
        auto landmark = std::make_shared<LandmarkVariable>(1, Eigen::Vector3d::Zero());
        graph->add_variable(landmark);

        for (int i = 0; i < 3; ++i) {
            graph->add_factor(
                std::make_shared<GenericPriorFactor>(10 + i, landmark.get(), Eigen::Vector3d::Zero(), 1.0));
        }

        outlier_factor =
            std::make_shared<GenericPriorFactor>(20, landmark.get(), Eigen::Vector3d(100.0, 0.0, 0.0), 1.0);
        graph->add_factor(outlier_factor);
        graph->finalize_structure();
        return graph;
    };

    OptimizerSettings settings;
    settings.method = OptimizerMethod::GaussNewton;
    settings.max_num_iterations = 50;
    settings.step_tolerance = 1e-10;
    settings.residual_tolerance = 1e-10;

    SECTION("without a kernel the outlier dominates")
    {
        std::shared_ptr<Factor> outlier_factor;
        auto graph = make_graph(outlier_factor);

        SparseOptimizer optimizer;
        optimizer.setup(graph, settings);
        optimizer.optimize();

        REQUIRE(std::abs(graph->get_variable(1)->value().x() - 25.0) < 1e-6);
        REQUIRE(std::abs(graph->robust_cost() - graph->quadratic_cost()) < 1e-12);
    }

    SECTION("with a Huber kernel the outlier is down-weighted")
    {
        std::shared_ptr<Factor> outlier_factor;
        auto graph = make_graph(outlier_factor);
        outlier_factor->set_kernel(std::make_shared<HuberKernel>(1.0));

        SparseOptimizer optimizer;
        optimizer.setup(graph, settings);
        optimizer.optimize();

        // Stationarity gives 3*x + (x - 100)/|x - 100| = 0, so x = 1/3
        REQUIRE(std::abs(graph->get_variable(1)->value().x() - 1.0 / 3.0) < 1e-5);
        REQUIRE(graph->robust_cost() < graph->quadratic_cost());
    }

    SECTION("the same problem with Levenberg-Marquardt")
    {
        std::shared_ptr<Factor> outlier_factor;
        auto graph = make_graph(outlier_factor);
        outlier_factor->set_kernel(std::make_shared<HuberKernel>(1.0));

        OptimizerSettings lm_settings = settings;
        lm_settings.method = OptimizerMethod::LevenbergMarquardt;

        SparseOptimizer optimizer;
        optimizer.setup(graph, lm_settings);
        optimizer.optimize();

        REQUIRE(optimizer.current_stats_.valid);
        REQUIRE(std::abs(graph->get_variable(1)->value().x() - 1.0 / 3.0) < 1e-5);
        REQUIRE(graph->robust_cost() < graph->quadratic_cost());
        REQUIRE(std::abs(2.0 * graph->robust_cost() - optimizer.current_stats_.chi2) < 1e-12);
    }

    SECTION("invalid delta is rejected")
    {
        REQUIRE_THROWS_AS(HuberKernel(0.0), std::invalid_argument);
        REQUIRE_THROWS_AS(HuberKernel(-1.0), std::invalid_argument);
    }
}