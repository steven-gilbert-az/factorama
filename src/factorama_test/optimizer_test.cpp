#include <sstream>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include "factorama/sparse_optimizer.hpp"
#include "factorama/factor_graph.hpp"
#include "factorama/kernels.hpp"
#include "factorama/bearing_observation_factor.hpp"
#include "factorama/generic_prior_factor.hpp"
#include "factorama/position_variable.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama_test/test_utils.hpp"

using namespace factorama;

constexpr double precision_tol = 1e-6;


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


TEST_CASE("SparseOptimizer reuses pattern analysis and re-solves after edits", "[optimizer][edit]")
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

    // Changing only a variable value must reuse the analyzed sparsity pattern
    auto last_var = graph->get_all_variables().back();
    last_var->apply_increment(Eigen::VectorXd::Constant(last_var->size(), 0.01));
    optimizer.optimize();
    REQUIRE(optimizer.current_stats_.valid);
    REQUIRE(optimizer.solver_cache().pattern_analysis_count() == 1);

    // Remove two landmarks and add a new one with measurements
    graph->force_remove_variable(17);
    graph->force_remove_variable(18);

    const Eigen::Vector3d new_landmark_truth(15.0, 0.0, 0.0);
    auto new_landmark = std::make_shared<PositionVariable>(100, Eigen::Vector3d(15.0, 1.0, 1.0));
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

    // optimize() auto-finalizes the edited graph and re-analyzes the new pattern
    REQUIRE_FALSE(graph->is_structure_finalized());
    optimizer.optimize();

    REQUIRE(graph->is_structure_finalized());
    REQUIRE(graph->num_values() == values_before_edits - 6 + 3);
    REQUIRE(optimizer.current_stats_.valid);
    REQUIRE(optimizer.solver_cache().pattern_analysis_count() == 2);
    REQUIRE(optimizer.current_stats_.residual_norm < optimizer.initial_stats_.residual_norm);
}


TEST_CASE("Huber kernel limits the influence of an outlier", "[optimizer][kernel]")
{
    auto make_graph = [](std::shared_ptr<Factor>& outlier_factor) {
        auto graph = std::make_shared<FactorGraph>();
        auto landmark = std::make_shared<PositionVariable>(1, Eigen::Vector3d::Zero());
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

TEST_CASE("SparseOptimizer set_logger and ostream print helpers redirect output", "[optimizer][logging]")
{
    auto graph = std::make_shared<FactorGraph>();
    auto var = graph->emplace_variable<PositionVariable>(Eigen::Vector3d(1.0, -2.0, 0.5));
    graph->emplace_factor<GenericPriorFactor>(var.get(), Eigen::Vector3d::Zero(), 1.0);
    graph->finalize_structure();

    std::ostringstream dft_out;
    REQUIRE(graph->detailed_factor_test(1e-5, true, dft_out));
    REQUIRE(dft_out.str().find("ALL FACTORS PASSED") != std::string::npos);

    OptimizerSettings settings;
    settings.method = OptimizerMethod::GaussNewton;
    settings.verbose = true;

    SparseOptimizer opt;
    std::ostringstream opt_out;
    opt.set_logger(&opt_out);
    opt.setup(graph, settings);
    opt.optimize();

    REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
    REQUIRE(opt_out.str().find("SparseOptimizer Summary") != std::string::npos);

    std::ostringstream cov_out;
    opt.print_all_covariances(cov_out);
    REQUIRE(cov_out.str().find("Printing out all covariances") != std::string::npos);

    // nullptr logger silences output even when verbose == true
    opt.set_logger(nullptr);
    opt.setup(graph, settings);
    opt.optimize();
    REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
}
