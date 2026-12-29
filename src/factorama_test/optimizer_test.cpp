#include <atomic>
#include <sstream>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include "factorama/sparse_optimizer.hpp"
#include "factorama/generic_variable.hpp"
#include "factorama/orientation_between_factor.hpp"
#include "factorama/pose_prior_factors.hpp"
#include "factorama/pose_between_factors.hpp"
#include "factorama/factor_graph.hpp"
#include "factorama/kernels.hpp"
#include "factorama/bearing_observation_factor.hpp"
#include "factorama/generic_between_factor.hpp"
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
        std::make_shared<GenericPriorFactor>(200, new_landmark, new_landmark_truth, 0.04));

    int bearing_id = 300;
    for (int pose_id : {0, 2, 4, 6, 8}) {
        auto pose = std::dynamic_pointer_cast<PoseVariable>(graph->get_variable(pose_id));
        REQUIRE(pose != nullptr);

        const Eigen::Vector3d p_C = pose->dcm_CW() * (new_landmark_truth - pose->pos_W());
        graph->add_factor(std::make_shared<BearingObservationFactor>(bearing_id++, pose, new_landmark,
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
                std::make_shared<GenericPriorFactor>(10 + i, landmark, Eigen::Vector3d::Zero(), 1.0));
        }

        outlier_factor =
            std::make_shared<GenericPriorFactor>(20, landmark, Eigen::Vector3d(100.0, 0.0, 0.0), 1.0);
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
    graph->emplace_factor<GenericPriorFactor>(var, Eigen::Vector3d::Zero(), 1.0);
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


TEST_CASE("SparseOptimizer selected-inverse and cross-variable covariance match dense inverse", "[optimizer][covariance]")
{
    auto graph = std::make_shared<FactorGraph>();

    // Chain of 4 poses + 3 landmarks so both adjacent (in-pattern) and distant (out-of-pattern) pairs exist
    auto p0 = graph->emplace_variable<PoseVariable>(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Matrix3d::Identity());
    auto p1 = graph->emplace_variable<PoseVariable>(Eigen::Vector3d(2.0, 0.2, 0.1), ExpMapSO3(Eigen::Vector3d(0.02, -0.03, 0.05)));
    auto p2 = graph->emplace_variable<PoseVariable>(Eigen::Vector3d(4.1, -0.1, 0.2), ExpMapSO3(Eigen::Vector3d(-0.01, 0.04, -0.02)));
    auto p3 = graph->emplace_variable<PoseVariable>(Eigen::Vector3d(6.0, 0.3, -0.1), ExpMapSO3(Eigen::Vector3d(0.03, 0.01, 0.04)));

    auto lm0 = graph->emplace_variable<PositionVariable>(Eigen::Vector3d(1.0, 2.0, 5.0));
    auto lm1 = graph->emplace_variable<PositionVariable>(Eigen::Vector3d(3.0, -1.5, 6.0));
    auto lm2 = graph->emplace_variable<PositionVariable>(Eigen::Vector3d(5.0, 1.8, 5.5));

    // Anchor p0 with separate position + orientation priors (tests uncoupled-component fallback on p0 if needed)
    graph->emplace_factor<PosePositionPriorFactor>(p0, p0->pos_W(), 0.1);
    graph->emplace_factor<PoseOrientationPriorFactor>(p0, p0->dcm_CW(), 0.05);

    auto d01 = graph->emplace_variable<GenericVariable>(p1->pos_W() - p0->pos_W());
    auto d12 = graph->emplace_variable<GenericVariable>(p2->pos_W() - p1->pos_W());
    auto d23 = graph->emplace_variable<GenericVariable>(p3->pos_W() - p2->pos_W());
    d01->set_constant(true);
    d12->set_constant(true);
    d23->set_constant(true);
    graph->emplace_factor<PosePositionBetweenFactor>(p0, p1, d01, 0.2, true);
    graph->emplace_factor<PosePositionBetweenFactor>(p1, p2, d12, 0.2, true);
    graph->emplace_factor<PosePositionBetweenFactor>(p2, p3, d23, 0.2, true);

    graph->emplace_factor<OrientationBetweenFactor>(p0, p1, p1->dcm_CW() * p0->dcm_CW().transpose(), 0.1);
    graph->emplace_factor<OrientationBetweenFactor>(p1, p2, p2->dcm_CW() * p1->dcm_CW().transpose(), 0.1);
    graph->emplace_factor<OrientationBetweenFactor>(p2, p3, p3->dcm_CW() * p2->dcm_CW().transpose(), 0.1);

    auto add_obs = [&](const std::shared_ptr<PoseVariable>& pose, const std::shared_ptr<PositionVariable>& lm) {
        Eigen::Vector3d b = (pose->dcm_CW() * (lm->pos_W() - pose->pos_W())).normalized();
        graph->emplace_factor<BearingObservationFactor>(pose, lm, b, 0.02);
    };
    add_obs(p0, lm0); add_obs(p1, lm0); add_obs(p2, lm0);
    add_obs(p1, lm1); add_obs(p2, lm1); add_obs(p3, lm1);
    add_obs(p2, lm2); add_obs(p3, lm2);
    graph->emplace_factor<GenericPriorFactor>(lm2, lm2->pos_W(), 0.5);

    graph->finalize_structure();
    OptimizerSettings settings;
    settings.method = OptimizerMethod::LevenbergMarquardt;
    settings.verbose = false;

    SparseOptimizer opt;
    opt.setup(graph, settings);
    opt.optimize();
    REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);

    // Reference: exact dense inverse of H = J^T J
    const Eigen::MatrixXd J = graph->compute_full_jacobian_matrix();
    const Eigen::MatrixXd H = J.transpose() * J;
    const Eigen::MatrixXd Sigma_dense = H.inverse();

    opt.prepare_to_estimate_covariances();

    std::vector<std::shared_ptr<Variable>> vars = {p0, p1, p2, p3, lm0, lm1, lm2};
    for (const auto& va : vars) {
        bool pa_ok = false;
        const auto pa = graph->variable_placement(va->id(), pa_ok);
        REQUIRE(pa_ok);

        bool valid = false;
        const Eigen::MatrixXd cov_aa = opt.estimate_covariance(va, valid);
        REQUIRE(valid);
        const Eigen::MatrixXd expected_aa = Sigma_dense.block(pa.index, pa.index, pa.dim, pa.dim);
        REQUIRE((cov_aa - expected_aa).norm() < 1e-8);

        for (const auto& vb : vars) {
            bool pb_ok = false;
            const auto pb = graph->variable_placement(vb->id(), pb_ok);
            REQUIRE(pb_ok);

            bool cross_valid = false;
            const Eigen::MatrixXd cov_ab = opt.estimate_covariance(va, vb, cross_valid);
            REQUIRE(cross_valid);
            const Eigen::MatrixXd expected_ab = Sigma_dense.block(pa.index, pb.index, pa.dim, pb.dim);
            REQUIRE((cov_ab - expected_ab).norm() < 1e-8);
        }
    }
}

TEST_CASE("SparseOptimizer stop_flag cancels cleanly", "[optimizer][stop_flag]")
{
    auto build_simple_graph = []() {
        auto graph = std::make_shared<FactorGraph>();
        std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
        std::vector<Eigen::Vector3d> gt_landmark_positions;
        CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
        *graph = CreateGraphWithLandmarks(gt_camera_poses, gt_landmark_positions, true, false, true, 0.04, 1.0);
        graph->finalize_structure();
        return graph;
    };

    for (OptimizerMethod method : {OptimizerMethod::GaussNewton, OptimizerMethod::LevenbergMarquardt}) {
        // Pre-set stop_flag stops before iteration 0 without modifying variables
        auto graph = build_simple_graph();
        const Eigen::VectorXd initial_values = graph->get_variable_vector();

        std::atomic<bool> stop{true};
        OptimizerSettings settings;
        settings.method = method;
        settings.max_num_iterations = 20;
        settings.stop_flag = &stop;

        SparseOptimizer opt;
        opt.setup(graph, settings);
        opt.optimize();

        REQUIRE(opt.current_stats_.valid);
        REQUIRE(opt.current_stats_.status == OptimizerStatus::STOPPED);
        REQUIRE(opt.current_stats_.current_iteration == 0);
        REQUIRE((graph->get_variable_vector() - initial_values).norm() == 0.0);

        // Clearing stop_flag allows normal convergence
        stop.store(false);
        opt.setup(graph, settings);
        opt.optimize();

        REQUIRE(opt.current_stats_.valid);
        REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
        REQUIRE(opt.current_stats_.current_iteration > 0);
        REQUIRE(opt.current_stats_.residual_norm < opt.initial_stats_.residual_norm);
    }

    // Mid-solve cancellation: trip stop_flag during the 2nd Jacobian evaluation
    class TriggerStopFactor : public Factor
    {
    public:
        TriggerStopFactor(int id, std::shared_ptr<Variable> var, std::atomic<bool>& flag, int trigger_call)
            : var_(std::move(var)), flag_(flag), trigger_call_(trigger_call)
        {
            id_ = id;
        }
        int residual_size() const override { return var_->size(); }
        FactorType::FactorTypeEnum type() const override { return FactorType::custom; }
        std::vector<std::shared_ptr<Variable>> variables() override { return {var_}; }
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override { result = var_->value(); }
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override
        {
            if (++calls_ >= trigger_call_) {
                flag_.store(true, std::memory_order_relaxed);
            }
            jacobians = {Eigen::MatrixXd::Identity(var_->size(), var_->size())};
        }

    private:
        std::shared_ptr<Variable> var_;
        std::atomic<bool>& flag_;
        int trigger_call_;
        mutable int calls_ = 0;
    };

    for (OptimizerMethod method : {OptimizerMethod::GaussNewton, OptimizerMethod::LevenbergMarquardt}) {
        auto graph = std::make_shared<FactorGraph>();
        auto v = graph->emplace_variable<GenericVariable>(Eigen::Vector3d(10.0, -5.0, 2.0));
        std::atomic<bool> stop{false};
        graph->add_factor(std::make_shared<TriggerStopFactor>(AUTO_ID, v, stop, 2));
        graph->finalize_structure();

        OptimizerSettings settings;
        settings.method = method;
        settings.max_num_iterations = 20;
        settings.force_all_iterations = true;
        settings.stop_flag = &stop;

        SparseOptimizer opt;
        opt.setup(graph, settings);
        opt.optimize();

        REQUIRE(opt.current_stats_.valid);
        REQUIRE(opt.current_stats_.status == OptimizerStatus::STOPPED);
        REQUIRE(opt.current_stats_.current_iteration >= 1);
        REQUIRE(opt.current_stats_.current_iteration < 20);
    }
}

TEST_CASE("SchurComplement matches SparseLDLT across BA, coupled landmarks, kernels, and fallback",
          "[optimizer][schur]")
{
    auto build_ba_graph = [](bool couple_two_landmarks, bool with_huber_and_disabled) {
        auto graph = std::make_shared<FactorGraph>();
        std::vector<Eigen::Matrix<double, 6, 1>> gt_camera_poses;
        std::vector<Eigen::Vector3d> gt_landmark_positions;
        CreateSimpleScenario(gt_camera_poses, gt_landmark_positions);
        *graph = CreateGraphWithLandmarks(gt_camera_poses, gt_landmark_positions, true, false, true, 0.04, 1.0);

        if (couple_two_landmarks) {
            auto lms = graph->get_variables_of_type<PositionVariable>();
            REQUIRE(lms.size() >= 2);
            auto diff = graph->emplace_variable<GenericVariable>(Eigen::Vector3d(lms[1]->pos_W() - lms[0]->pos_W()));
            diff->set_constant(true);
            graph->emplace_factor<GenericBetweenFactor>(lms[0], lms[1], diff, 0.5);
        }

        if (with_huber_and_disabled) {
            auto kernel = std::make_shared<HuberKernel>(1.5);
            const auto& factors = graph->get_all_factors();
            for (size_t i = 0; i < factors.size(); ++i) {
                if (factors[i]->type() == FactorType::bearing_observation) {
                    factors[i]->set_kernel(kernel);
                    if (i % 7 == 0) {
                        factors[i]->set_enabled(false);
                    }
                }
            }
        }

        graph->finalize_structure();
        return graph;
    };

    for (bool couple : {false, true}) {
        for (bool robust : {false, true}) {
            for (OptimizerMethod method : {OptimizerMethod::GaussNewton, OptimizerMethod::LevenbergMarquardt}) {
                auto g_ldlt = build_ba_graph(couple, robust);
                auto g_schur = build_ba_graph(couple, robust);

                OptimizerSettings settings;
                settings.method = method;
                settings.max_num_iterations = 15;
                settings.step_tolerance = 1e-10;
                settings.residual_tolerance = 1e-10;
                settings.verbose = false;

                SparseOptimizer opt_ldlt;
                settings.linear_solver = LinearSolverType::SparseLDLT;
                opt_ldlt.setup(g_ldlt, settings);
                opt_ldlt.optimize();

                SparseOptimizer opt_schur;
                settings.linear_solver = LinearSolverType::SchurComplement;
                opt_schur.setup(g_schur, settings);
                opt_schur.optimize();

                REQUIRE(opt_ldlt.current_stats_.status == OptimizerStatus::SUCCESS);
                REQUIRE(opt_schur.current_stats_.status == OptimizerStatus::SUCCESS);
                REQUIRE(std::abs(opt_schur.current_stats_.chi2 - opt_ldlt.current_stats_.chi2) < 1e-8);
                REQUIRE((g_schur->get_variable_vector() - g_ldlt->get_variable_vector()).norm() < 1e-8);
                REQUIRE(opt_ldlt.timings().total_s >= 0.0);
                REQUIRE_FALSE(opt_ldlt.timings().schur.valid);
                REQUIRE(opt_schur.timings().total_s >= 0.0);
                REQUIRE(opt_schur.timings().schur.valid);
                REQUIRE(opt_schur.timings().schur.solve_calls > 0);
            }
        }
    }

    // Pure pose graph (no landmarks): SchurComplement must fall back cleanly to SparseLDLT
    auto build_pose_only_graph = []() {
        auto g = std::make_shared<FactorGraph>();
        auto p0 = g->emplace_variable<PoseVariable>(Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Matrix3d::Identity());
        auto p1 = g->emplace_variable<PoseVariable>(Eigen::Vector3d(1.2, -0.3, 0.1), Eigen::Matrix3d::Identity());
        auto p2 = g->emplace_variable<PoseVariable>(Eigen::Vector3d(2.1, 0.2, -0.1), Eigen::Matrix3d::Identity());
        p0->set_constant(true);
        auto step = g->emplace_variable<PoseVariable>(Eigen::Vector3d(1.0, 0.0, 0.0), Eigen::Matrix3d::Identity());
        step->set_constant(true);
        g->emplace_factor<PoseBetweenFactor>(p0, p1, step, 0.1, 0.05);
        g->emplace_factor<PoseBetweenFactor>(p1, p2, step, 0.1, 0.05);
        g->emplace_factor<PosePriorFactor>(p2, Eigen::Vector3d(2.0, 0.0, 0.0), Eigen::Matrix3d::Identity(), 0.2, 0.1);
        g->finalize_structure();
        return g;
    };

    auto g_pose_ldlt = build_pose_only_graph();
    auto g_pose_schur = build_pose_only_graph();
    OptimizerSettings pose_settings;
    pose_settings.method = OptimizerMethod::LevenbergMarquardt;
    pose_settings.linear_solver = LinearSolverType::SparseLDLT;
    SparseOptimizer opt_p1;
    opt_p1.setup(g_pose_ldlt, pose_settings);
    opt_p1.optimize();

    pose_settings.linear_solver = LinearSolverType::SchurComplement;
    SparseOptimizer opt_p2;
    opt_p2.setup(g_pose_schur, pose_settings);
    opt_p2.optimize();

    REQUIRE(opt_p2.current_stats_.status == OptimizerStatus::SUCCESS);
    REQUIRE((g_pose_schur->get_variable_vector() - g_pose_ldlt->get_variable_vector()).norm() < 1e-10);
}

TEST_CASE("Multithreaded optimization matches single-threaded (num_threads and pinned executor)",
          "[optimizer][parallel]")
{
    // Build a graph large enough to exceed parallel thresholds (>= 400 landmarks, >= 2100 bearing factors)
    auto build_large_ba = []() {
        auto g = std::make_shared<FactorGraph>();
        const int num_poses = 12;
        const int num_lms = 450;
        std::vector<std::shared_ptr<PoseVariable>> poses;
        poses.reserve(num_poses);
        for (int k = 0; k < num_poses; ++k) {
            const double angle = 0.25 * k;
            Eigen::Vector3d p_true(10.0 * std::cos(angle), 10.0 * std::sin(angle), -5.0);
            Eigen::Vector3d p_init = (k == 0) ? p_true : (p_true + Eigen::Vector3d(0.15, -0.1, 0.08));
            auto pv = g->emplace_variable<PoseVariable>(p_init, Eigen::Matrix3d::Identity());
            if (k == 0) {
                pv->set_constant(true);
            }
            poses.push_back(pv);
        }
        auto huber = std::make_shared<HuberKernel>(2.0);
        for (int l = 0; l < num_lms; ++l) {
            const double a = 2.0 * M_PI * static_cast<double>(l) / num_lms;
            const double r = 4.0 + (l % 5);
            Eigen::Vector3d lm_true(r * std::cos(a), r * std::sin(a), 1.0 + 0.1 * (l % 7));
            Eigen::Vector3d lm_init = lm_true + Eigen::Vector3d(0.2, -0.15, 0.1);
            auto lv = g->emplace_variable<PositionVariable>(lm_init);
            for (int j = 0; j < 5; ++j) {
                const int k = (l + j) % num_poses;
                const double angle = 0.25 * k;
                Eigen::Vector3d p_true(10.0 * std::cos(angle), 10.0 * std::sin(angle), -5.0);
                Eigen::Vector3d b = (lm_true - p_true).normalized();
                auto f = g->emplace_factor<BearingObservationFactor>(poses[static_cast<size_t>(k)], lv, b, 0.01);
                f->set_kernel(huber);
            }
        }
        g->finalize_structure();
        return g;
    };

    auto g_1t = build_large_ba();
    OptimizerSettings base;
    base.method = OptimizerMethod::LevenbergMarquardt;
    base.linear_solver = LinearSolverType::SchurComplement;
    base.max_num_iterations = 8;
    base.step_tolerance = 1e-10;
    base.residual_tolerance = 1e-10;
    base.num_threads = 1;

    SparseOptimizer opt_1t;
    opt_1t.setup(g_1t, base);
    opt_1t.optimize();
    REQUIRE(opt_1t.current_stats_.status == OptimizerStatus::SUCCESS);
    const Eigen::VectorXd ref_x = g_1t->get_variable_vector();

    // Test simple num_threads = 2 and 4
    for (int threads : {2, 4}) {
        auto g_mt = build_large_ba();
        OptimizerSettings s = base;
        s.num_threads = threads;
        SparseOptimizer opt_mt;
        opt_mt.setup(g_mt, s);
        opt_mt.optimize();
        REQUIRE(opt_mt.current_stats_.status == OptimizerStatus::SUCCESS);
        REQUIRE(std::abs(opt_mt.current_stats_.chi2 - opt_1t.current_stats_.chi2) < 1e-8);
        REQUIRE((g_mt->get_variable_vector() - ref_x).norm() < 1e-8);
    }

    // Test external pinned ThreadPoolExecutor overriding num_threads
    ThreadPoolExecutor pinned_pool(std::vector<int>{0, 1});
    auto g_pinned = build_large_ba();
    OptimizerSettings s_pinned = base;
    s_pinned.num_threads = 1;
    s_pinned.executor = &pinned_pool;
    SparseOptimizer opt_pinned;
    opt_pinned.setup(g_pinned, s_pinned);
    opt_pinned.optimize();
    REQUIRE(opt_pinned.current_stats_.status == OptimizerStatus::SUCCESS);
    REQUIRE(std::abs(opt_pinned.current_stats_.chi2 - opt_1t.current_stats_.chi2) < 1e-8);
    REQUIRE((g_pinned->get_variable_vector() - ref_x).norm() < 1e-8);
}

TEST_CASE("SparseOptimizer LM succeeds when starting at a stationary optimum (zero and non-zero residual)", "[optimizer][lm]")
{
    // 1. Overdetermined non-zero-residual stationary optimum:
    //    Two conflicting isotropic priors at x = 0 and x = 2 (sigma = 1) have exact optimum x* = 1
    //    with non-zero chi2 = 6.0 (cost = 3.0) and zero gradient.
    {
        auto graph = std::make_shared<FactorGraph>();
        auto x = graph->emplace_variable<GenericVariable>(Eigen::Vector3d(1.0, 1.0, 1.0));
        graph->emplace_factor<GenericPriorFactor>(x, Eigen::Vector3d(0.0, 0.0, 0.0), 1.0);
        graph->emplace_factor<GenericPriorFactor>(x, Eigen::Vector3d(2.0, 2.0, 2.0), 1.0);
        graph->finalize_structure();

        OptimizerSettings settings;
        settings.method = OptimizerMethod::LevenbergMarquardt;
        settings.linear_solver = LinearSolverType::SparseLDLT;
        settings.step_tolerance = 1e-8;
        settings.residual_tolerance = 1e-10;
        settings.max_num_iterations = 20;

        SparseOptimizer opt;
        opt.setup(graph, settings);
        opt.optimize();

        REQUIRE(opt.current_stats_.valid);
        REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
        REQUIRE(opt.current_stats_.current_iteration == 1);
        REQUIRE(opt.current_stats_.chi2 > 5.9);
        REQUIRE((x->value() - Eigen::Vector3d(1.0, 1.0, 1.0)).norm() < 1e-10);

        // Perturb away from optimum, re-solve back to x*, and verify calling optimize() again succeeds
        x->set_value_from_vector(Eigen::Vector3d(1.5, 0.2, -0.7));
        opt.setup(graph, settings);
        opt.optimize();
        REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
        REQUIRE((x->value() - Eigen::Vector3d(1.0, 1.0, 1.0)).norm() < 1e-8);

        opt.setup(graph, settings);
        opt.optimize();
        REQUIRE(opt.current_stats_.valid);
        REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
        REQUIRE(opt.current_stats_.current_iteration == 1);
    }

    // 2. Exact zero-residual optimum on a BA graph with both SparseLDLT and SchurComplement
    for (auto solver : {LinearSolverType::SparseLDLT, LinearSolverType::SchurComplement}) {
        auto graph = std::make_shared<FactorGraph>();
        auto p0 = graph->emplace_variable<PoseVariable>(Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity());
        p0->set_constant(true);
        const Eigen::Vector3d p1_true(1.0, 0.0, 0.0);
        auto p1 = graph->emplace_variable<PoseVariable>(p1_true, Eigen::Matrix3d::Identity());
        graph->emplace_factor<PosePositionPriorFactor>(p1, p1_true, 0.1);

        const std::vector<Eigen::Vector3d> pts = {
            {-1.0, -0.5, 5.0}, {1.5, -0.5, 6.0}, {0.2, 1.0, 5.5},
            {-0.8, 1.2, 7.0},  {2.0, 0.8, 6.5},  {0.5, -1.2, 5.2},
        };
        for (const auto& pt : pts) {
            auto lm = graph->emplace_variable<PositionVariable>(pt);
            graph->emplace_factor<BearingObservationFactor>(p0, lm, pt.normalized(), 0.005);
            graph->emplace_factor<BearingObservationFactor>(p1, lm, (pt - p1_true).normalized(), 0.005);
        }
        graph->finalize_structure();

        OptimizerSettings settings;
        settings.method = OptimizerMethod::LevenbergMarquardt;
        settings.linear_solver = solver;
        settings.step_tolerance = 1e-8;
        settings.residual_tolerance = 1e-10;
        settings.max_num_iterations = 20;

        SparseOptimizer opt;
        opt.setup(graph, settings);
        opt.optimize();

        REQUIRE(opt.current_stats_.valid);
        REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
        REQUIRE(opt.current_stats_.current_iteration == 1);
        REQUIRE(opt.current_stats_.chi2 < 1e-12);
    }

    // 3. Scale-invariant Marquardt damping: weakly-weighted graph (sigma = 1000 -> H ~ 1e-6)
    //    starting away from the optimum must NOT falsely stop at iteration 1 under initial_lambda = 1e-3.
    {
        auto graph = std::make_shared<FactorGraph>();
        auto x = graph->emplace_variable<GenericVariable>(Eigen::Vector3d(10.0, -5.0, 3.0));
        graph->emplace_factor<GenericPriorFactor>(x, Eigen::Vector3d(0.0, 0.0, 0.0), 1000.0);
        graph->finalize_structure();

        OptimizerSettings settings;
        settings.method = OptimizerMethod::LevenbergMarquardt;
        settings.linear_solver = LinearSolverType::SparseLDLT;
        settings.initial_lambda = 1e-3;
        settings.step_tolerance = 1e-6;
        settings.residual_tolerance = 1e-12;
        settings.gradient_tolerance = 1e-12;
        settings.max_num_iterations = 20;

        SparseOptimizer opt;
        opt.setup(graph, settings);
        opt.optimize();

        REQUIRE(opt.current_stats_.valid);
        REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
        REQUIRE(x->value().norm() < 1e-5);
    }

    // 4. High-weight stiff graph (sigma = 1e-4 -> H ~ 1e8) starting at a non-zero-residual optimum
    //    converges cleanly via the unscaled lightly-damped step check even if ||J^T r||_inf > gradient_tolerance.
    {
        auto graph = std::make_shared<FactorGraph>();
        auto x = graph->emplace_variable<GenericVariable>(Eigen::Vector3d(1.0 + 1e-12, 1.0 - 1e-12, 1.0));
        graph->emplace_factor<GenericPriorFactor>(x, Eigen::Vector3d(0.0, 0.0, 0.0), 1e-4);
        graph->emplace_factor<GenericPriorFactor>(x, Eigen::Vector3d(2.0, 2.0, 2.0), 1e-4);
        graph->finalize_structure();

        OptimizerSettings settings;
        settings.method = OptimizerMethod::LevenbergMarquardt;
        settings.linear_solver = LinearSolverType::SparseLDLT;
        settings.step_tolerance = 1e-8;
        settings.gradient_tolerance = 1e-10;
        settings.max_num_iterations = 10;

        SparseOptimizer opt;
        opt.setup(graph, settings);
        opt.optimize();

        REQUIRE(opt.current_stats_.valid);
        REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
        REQUIRE(opt.current_stats_.current_iteration == 1);
        REQUIRE((x->value() - Eigen::Vector3d(1.0, 1.0, 1.0)).norm() < 1e-9);
    }

    // 5. Small learning_rate on a non-stationary graph must NOT trigger false stationary convergence.
    {
        auto graph = std::make_shared<FactorGraph>();
        auto x = graph->emplace_variable<GenericVariable>(Eigen::Vector3d(5.0, 0.0, 0.0));
        graph->emplace_factor<GenericPriorFactor>(x, Eigen::Vector3d(0.0, 0.0, 0.0), 1.0);
        graph->finalize_structure();

        OptimizerSettings settings;
        settings.method = OptimizerMethod::LevenbergMarquardt;
        settings.linear_solver = LinearSolverType::SparseLDLT;
        settings.learning_rate = 1e-4;
        settings.step_tolerance = 1e-3; // scaled step 5e-4 < 1e-3, but unscaled step 5.0 >> 1e-3
        settings.residual_tolerance = 1e-12;
        settings.gradient_tolerance = 1e-10;
        settings.max_num_iterations = 5;

        SparseOptimizer opt;
        opt.setup(graph, settings);
        opt.optimize();

        REQUIRE(opt.current_stats_.valid);
        REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);
        REQUIRE(x->value().x() < 5.0);
    }
}
