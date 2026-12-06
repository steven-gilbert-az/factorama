#include <catch2/catch_test_macros.hpp>
#include <Eigen/Dense>
// Random things
#include "factorama_test/test_utils.hpp"
#include "factorama/factor_graph.hpp"
#include "factorama/random_utils.hpp"
#include "factorama/numerical_jacobian.hpp"

// Variables
#include "factorama/generic_variable.hpp"
#include "factorama/inverse_range_variable.hpp"
#include "factorama/landmark_variable.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/rotation_variable.hpp"


// Factors
#include "factorama/bearing_observation_factor.hpp"
#include "factorama/bearing_projection_factor_2d.hpp"
#include "factorama/generic_between_factor.hpp"
#include "factorama/generic_prior_factor.hpp"
#include "factorama/inverse_range_bearing_factor.hpp"
#include "factorama/pose_between_factors.hpp"
#include "factorama/pose_prior_factors.hpp"
#include "factorama/rotation_prior_factor.hpp"


using namespace factorama;


TEST_CASE("BasicResidualSanityTest", "[residual][factor]")
{

    // Setup: pose at origin with identity rotation
    Eigen::Matrix<double, 6, 1> pose_vec;
    pose_vec.setZero(); // [tx, ty, tz, rx, ry, rz]
    auto pose = std::make_shared<PoseVariable>(1, pose_vec);

    // Landmark directly in front of camera
    Eigen::Vector3d landmark_pos(0.0, 0.0, 5.0);
    auto landmark = std::make_shared<LandmarkVariable>(2, landmark_pos);

    // Perfect bearing vector
    Eigen::Vector3d expected_bearing_C(0.0, 0.0, 1.0);

    // Create factor and graph
    auto factor = std::make_shared<BearingObservationFactor>(0, pose.get(), landmark.get(), expected_bearing_C, 1.0);
    auto prior1 = std::make_shared<PoseOrientationPriorFactor>(1, pose.get(), Eigen::Matrix3d::Identity(), 1.0);
    auto prior2 = std::make_shared<PosePositionPriorFactor>(2, pose.get(), Eigen::Vector3d::Zero(), 1.0);
    auto prior3 = std::make_shared<GenericPriorFactor>(3, landmark.get(), landmark_pos, 1.0);

    FactorGraph graph;
    graph.add_variable(pose);
    graph.add_variable(landmark);
    graph.add_factor(factor);
    graph.add_factor(prior1);
    graph.add_factor(prior2);
    graph.add_factor(prior3);
    graph.finalize_structure();

    SECTION("Residual should be near zero for perfect measurement")
    {
        Eigen::VectorXd residual = graph.compute_full_residual_vector();
        CAPTURE(residual);
        REQUIRE(residual.size() ==
                12); // bearing (3) + pose orientation prior (3) + pose position prior (3) + landmark prior (3)
        REQUIRE(is_approx_equal(residual, Eigen::VectorXd::Zero(12)));
    }

    SECTION("Residual should increase after landmark perturbation")
    {
        // Perturb landmark slightly
        landmark->set_pos_W(Eigen::Vector3d(0.1, 0.0, 5.0));

        Eigen::VectorXd residual = graph.compute_full_residual_vector();

        REQUIRE(residual.size() == 12);

        double norm = residual.norm();
        INFO("Residual norm after perturbation: " << norm);

        // Should be small but non-zero
        REQUIRE(norm > 0.0);
        REQUIRE(norm < 0.15); // sanity bound, adjusted for additional prior residuals
    }
}


TEST_CASE("GraphLayout assigns variable and factor positions", "[layout]")
{
    auto pose = std::make_shared<PoseVariable>(1, Eigen::Matrix<double, 6, 1>::Zero());
    auto landmark = std::make_shared<LandmarkVariable>(2, Eigen::Vector3d(0.0, 0.0, 5.0));
    auto fixed = std::make_shared<LandmarkVariable>(3, Eigen::Vector3d(1.0, 1.0, 1.0));
    fixed->set_constant(true);

    auto position_prior = std::make_shared<PosePositionPriorFactor>(10, pose.get(), Eigen::Vector3d::Zero(), 1.0);
    auto bearing = std::make_shared<BearingObservationFactor>(20, pose.get(), landmark.get(),
                                                              Eigen::Vector3d(0.0, 0.0, 1.0), 1.0);
    auto landmark_prior = std::make_shared<GenericPriorFactor>(30, landmark.get(),
                                                               Eigen::Vector3d(0.0, 0.0, 5.0), 1.0);

    GraphLayout layout;
    layout.build({pose, landmark, fixed}, {position_prior, bearing, landmark_prior});

    REQUIRE(layout.is_valid());
    REQUIRE(layout.num_values() == 9);    // pose (6) + landmark (3) + constant (0)
    REQUIRE(layout.num_residuals() == 9); // position prior (3) + bearing (3) + landmark prior (3)

    bool valid = false;

    auto pose_placement = layout.variable_placement(1, valid);
    REQUIRE(valid);
    REQUIRE(pose_placement.index == 0);
    REQUIRE(pose_placement.dim == 6);

    auto landmark_placement = layout.variable_placement(2, valid);
    REQUIRE(valid);
    REQUIRE(landmark_placement.index == 6);
    REQUIRE(landmark_placement.dim == 3);

    auto fixed_placement = layout.variable_placement(3, valid);
    REQUIRE(valid);
    REQUIRE(fixed_placement.dim == 0);

    auto prior_placement = layout.factor_placement(10, valid);
    REQUIRE(valid);
    REQUIRE(prior_placement.residual_index == 0);
    REQUIRE(prior_placement.residual_dim == 3);
    REQUIRE(prior_placement.variable_column_indices.size() == 1);
    REQUIRE(prior_placement.variable_column_indices[0] == 0);

    auto bearing_placement = layout.factor_placement(20, valid);
    REQUIRE(valid);
    REQUIRE(bearing_placement.residual_index == 3);
    REQUIRE(bearing_placement.residual_dim == 3);
    REQUIRE(bearing_placement.variable_column_indices.size() == 2);
    REQUIRE(bearing_placement.variable_column_indices[0] == 0);
    REQUIRE(bearing_placement.variable_column_indices[1] == 6);
}


TEST_CASE("GraphLayout rejects factors that reference unknown variables", "[layout]")
{
    auto pose = std::make_shared<PoseVariable>(1, Eigen::Matrix<double, 6, 1>::Zero());
    auto landmark = std::make_shared<LandmarkVariable>(2, Eigen::Vector3d(0.0, 0.0, 5.0));
    auto bearing = std::make_shared<BearingObservationFactor>(10, pose.get(), landmark.get(),
                                                              Eigen::Vector3d(0.0, 0.0, 1.0), 1.0);

    GraphLayout layout;

    // The landmark was never given to the layout
    REQUIRE_THROWS_AS(layout.build({pose}, {bearing}), std::runtime_error);
}


TEST_CASE("FactorGraph factor placements are keyed by factor ID", "[graph][factor]")
{
    auto variable = std::make_shared<GenericVariable>(1, Eigen::VectorXd::Zero(2));

    FactorGraph graph;
    graph.add_variable(variable);

    // Factor IDs deliberately do not match insertion order
    graph.add_factor(std::make_shared<GenericPriorFactor>(100, variable.get(), Eigen::VectorXd::Zero(2), 1.0));
    graph.add_factor(std::make_shared<GenericPriorFactor>(200, variable.get(), Eigen::VectorXd::Zero(2), 1.0));
    graph.add_factor(std::make_shared<GenericPriorFactor>(300, variable.get(), Eigen::VectorXd::Zero(2), 1.0));

    graph.finalize_structure();

    bool valid = false;

    auto placement_100 = graph.factor_placement(100, valid);
    REQUIRE(valid);
    REQUIRE(placement_100.residual_index == 0);
    REQUIRE(placement_100.residual_dim == 2);

    auto placement_200 = graph.factor_placement(200, valid);
    REQUIRE(valid);
    REQUIRE(placement_200.residual_index == 2);

    auto placement_300 = graph.factor_placement(300, valid);
    REQUIRE(valid);
    REQUIRE(placement_300.residual_index == 4);

    // An ID that was never added must not resolve
    graph.factor_placement(0, valid);
    REQUIRE_FALSE(valid);
}


TEST_CASE("Sparse Jacobian matches dense Jacobian", "[jacobian][graph]")
{
    Eigen::Matrix<double, 6, 1> pose_vec = Eigen::Matrix<double, 6, 1>::Zero();
    pose_vec(0) = 0.3;
    pose_vec(1) = -0.2;
    pose_vec(4) = 0.1;

    auto pose = std::make_shared<PoseVariable>(1, pose_vec);
    auto landmark = std::make_shared<LandmarkVariable>(2, Eigen::Vector3d(0.5, -0.3, 4.0));
    auto fixed_landmark = std::make_shared<LandmarkVariable>(3, Eigen::Vector3d(-0.4, 0.6, 6.0));
    fixed_landmark->set_constant(true);

    auto bearing_free = std::make_shared<BearingObservationFactor>(
        300, pose.get(), landmark.get(), Eigen::Vector3d(0.1, -0.05, 0.99).normalized(), 0.5);
    auto bearing_fixed = std::make_shared<BearingObservationFactor>(
        150, pose.get(), fixed_landmark.get(), Eigen::Vector3d(-0.1, 0.1, 0.99).normalized(), 0.7);
    auto position_prior = std::make_shared<PosePositionPriorFactor>(200, pose.get(), Eigen::Vector3d::Zero(), 0.8);
    auto orientation_prior =
        std::make_shared<PoseOrientationPriorFactor>(100, pose.get(), Eigen::Matrix3d::Identity(), 0.6);
    auto landmark_prior = std::make_shared<GenericPriorFactor>(400, landmark.get(),
                                                               Eigen::Vector3d(0.5, -0.3, 4.0), 0.9);

    FactorGraph graph;
    graph.add_variable(pose);
    graph.add_variable(fixed_landmark);
    graph.add_variable(landmark);

    // Factors are added out of ID order on purpose
    graph.add_factor(bearing_free);
    graph.add_factor(landmark_prior);
    graph.add_factor(orientation_prior);
    graph.add_factor(bearing_fixed);
    graph.add_factor(position_prior);
    graph.finalize_structure();

    const Eigen::MatrixXd dense = graph.compute_full_jacobian_matrix();
    const Eigen::SparseMatrix<double> sparse = graph.compute_sparse_jacobian_matrix();

    REQUIRE(dense.rows() == sparse.rows());
    REQUIRE(dense.cols() == sparse.cols());
    REQUIRE(is_approx_equal(dense, Eigen::MatrixXd(sparse), 1e-12));

    // Move a variable and make sure the sparse values are refreshed, not stale
    landmark->set_pos_W(Eigen::Vector3d(0.45, -0.25, 4.1));

    const Eigen::MatrixXd dense_after_move = graph.compute_full_jacobian_matrix();
    const Eigen::SparseMatrix<double> sparse_after_move = graph.compute_sparse_jacobian_matrix();

    REQUIRE(is_approx_equal(dense_after_move, Eigen::MatrixXd(sparse_after_move), 1e-12));

    // Robust kernels must scale both dense and sparse Jacobians consistently
    position_prior->set_kernel(std::make_shared<HuberKernel>(0.1));
    const Eigen::MatrixXd dense_with_kernel = graph.compute_full_jacobian_matrix();
    const Eigen::SparseMatrix<double> sparse_with_kernel = graph.compute_sparse_jacobian_matrix();
    REQUIRE(is_approx_equal(dense_with_kernel, Eigen::MatrixXd(sparse_with_kernel), 1e-12));
}


TEST_CASE("FactorGraph can be edited in place", "[graph][edit]")
{
    auto pose = std::make_shared<PoseVariable>(10, Eigen::Matrix<double, 6, 1>::Zero());
    pose->set_constant(true);

    auto landmark_a = std::make_shared<LandmarkVariable>(11, Eigen::Vector3d(-1.0, 0.0, 5.0));
    auto landmark_b = std::make_shared<LandmarkVariable>(12, Eigen::Vector3d(0.0, 0.0, 5.0));
    auto landmark_c = std::make_shared<LandmarkVariable>(13, Eigen::Vector3d(1.0, 0.0, 5.0));

    auto make_bearing = [&pose](int factor_id, LandmarkVariable* landmark) {
        const Eigen::Vector3d p_C = pose->dcm_CW() * (landmark->pos_W() - pose->pos_W());
        return std::make_shared<BearingObservationFactor>(factor_id, pose.get(), landmark, p_C.normalized(), 1.0);
    };

    auto bearing_a = make_bearing(100, landmark_a.get());
    auto bearing_b = make_bearing(101, landmark_b.get());
    auto bearing_c = make_bearing(102, landmark_c.get());
    auto prior_a = std::make_shared<GenericPriorFactor>(200, landmark_a.get(), landmark_a->pos_W(), 1.0);
    auto prior_b = std::make_shared<GenericPriorFactor>(201, landmark_b.get(), landmark_b->pos_W(), 1.0);
    auto prior_c = std::make_shared<GenericPriorFactor>(202, landmark_c.get(), landmark_c->pos_W(), 1.0);
    auto position_prior =
        std::make_shared<PosePositionPriorFactor>(300, pose.get(), Eigen::Vector3d::Zero(), 1.0);
    auto orientation_prior =
        std::make_shared<PoseOrientationPriorFactor>(301, pose.get(), Eigen::Matrix3d::Identity(), 1.0);

    FactorGraph graph;
    graph.add_variable(pose);
    graph.add_variable(landmark_a);
    graph.add_variable(landmark_b);
    graph.add_variable(landmark_c);

    graph.add_factor(bearing_a);
    graph.add_factor(bearing_b);
    graph.add_factor(bearing_c);
    graph.add_factor(prior_a);
    graph.add_factor(prior_b);
    graph.add_factor(prior_c);
    graph.add_factor(position_prior);
    graph.add_factor(orientation_prior);

    REQUIRE_FALSE(graph.is_structure_finalized());
    graph.finalize_structure();
    REQUIRE(graph.is_structure_finalized());
    REQUIRE(graph.num_values() == 9);    // three landmarks, the pose is constant
    REQUIRE(graph.num_residuals() == 24); // 3 bearings + 3 priors + 2 pose priors

    // Finalizing again with no edits must not rebuild anything
    graph.compute_sparse_jacobian_matrix();
    REQUIRE(graph.sparse_jacobian_valid());
    graph.finalize_structure();
    REQUIRE(graph.sparse_jacobian_valid());

    // A variable that a factor still uses cannot be removed
    REQUIRE_THROWS_AS(graph.remove_variable(11), std::runtime_error);
    graph.remove_factor(101);
    REQUIRE_THROWS_AS(graph.remove_variable(12), std::runtime_error); // prior 201 still uses it
    graph.remove_factor(201);
    REQUIRE_NOTHROW(graph.remove_variable(12));
    REQUIRE_FALSE(graph.is_structure_finalized());

    REQUIRE_THROWS_AS(graph.remove_variable(12), std::runtime_error);
    REQUIRE_THROWS_AS(graph.remove_factor(999), std::runtime_error);

    // Add a replacement landmark and its factors
    auto landmark_d = std::make_shared<LandmarkVariable>(14, Eigen::Vector3d(0.5, 0.0, 6.0));
    auto bearing_d = make_bearing(103, landmark_d.get());
    auto prior_d = std::make_shared<GenericPriorFactor>(203, landmark_d.get(), landmark_d->pos_W(), 1.0);

    graph.add_variable(landmark_d);
    REQUIRE_FALSE(graph.is_structure_finalized());
    graph.add_factor(bearing_d);
    graph.add_factor(prior_d);
    graph.finalize_structure();

    REQUIRE(graph.get_all_variables().size() == 4); // pose, A, C, D
    REQUIRE(graph.get_all_factors().size() == 8);   // 3 bearings + 3 priors + 2 pose priors
    REQUIRE(graph.num_values() == 9);
    REQUIRE(graph.num_residuals() == 24);

    bool valid = false;

    REQUIRE(graph.variable_placement(10, valid).dim == 0); // constant pose
    REQUIRE(valid);
    REQUIRE(graph.variable_placement(11, valid).index == 0);
    REQUIRE(valid);
    REQUIRE(graph.variable_placement(13, valid).index == 3);
    REQUIRE(valid);
    REQUIRE(graph.variable_placement(14, valid).index == 6);
    REQUIRE(valid);
    graph.variable_placement(12, valid); // removed
    REQUIRE_FALSE(valid);

    REQUIRE(graph.factor_placement(100, valid).residual_index == 0);
    REQUIRE(valid);
    REQUIRE(graph.factor_placement(102, valid).residual_index == 3);
    REQUIRE(valid);
    REQUIRE(graph.factor_placement(200, valid).residual_index == 6);
    REQUIRE(valid);
    REQUIRE(graph.factor_placement(202, valid).residual_index == 9);
    REQUIRE(valid);
    REQUIRE(graph.factor_placement(300, valid).residual_index == 12);
    REQUIRE(valid);
    REQUIRE(graph.factor_placement(301, valid).residual_index == 15);
    REQUIRE(valid);
    REQUIRE(graph.factor_placement(103, valid).residual_index == 18);
    REQUIRE(valid);
    REQUIRE(graph.factor_placement(203, valid).residual_index == 21);
    REQUIRE(valid);
    graph.factor_placement(101, valid); // removed
    REQUIRE_FALSE(valid);
    graph.factor_placement(201, valid); // removed
    REQUIRE_FALSE(valid);

    // A fresh graph built from the same final contents must look the same
    FactorGraph fresh;
    fresh.add_variable(pose);
    fresh.add_variable(landmark_a);
    fresh.add_variable(landmark_c);
    fresh.add_variable(landmark_d);
    fresh.add_factor(bearing_a);
    fresh.add_factor(bearing_c);
    fresh.add_factor(prior_a);
    fresh.add_factor(prior_c);
    fresh.add_factor(position_prior);
    fresh.add_factor(orientation_prior);
    fresh.add_factor(bearing_d);
    fresh.add_factor(prior_d);
    fresh.finalize_structure();

    REQUIRE(fresh.num_values() == graph.num_values());
    REQUIRE(fresh.num_residuals() == graph.num_residuals());
    REQUIRE(is_approx_equal(graph.compute_full_jacobian_matrix(), fresh.compute_full_jacobian_matrix(), 1e-12));
    REQUIRE(is_approx_equal(Eigen::MatrixXd(graph.compute_sparse_jacobian_matrix()),
                            Eigen::MatrixXd(fresh.compute_sparse_jacobian_matrix()), 1e-12));
    REQUIRE(is_approx_equal(graph.compute_full_residual_vector(), fresh.compute_full_residual_vector(), 1e-12));

    // Toggling variable constness and re-finalizing must rebuild the layout
    const int revision_before_unfreeze = graph.structure_revision();
    pose->set_constant(false);
    graph.finalize_structure();
    REQUIRE(graph.structure_revision() == revision_before_unfreeze + 1);
    REQUIRE(graph.num_values() == 15);
    REQUIRE(graph.compute_sparse_jacobian_matrix().cols() == 15);
}


TEST_CASE("FactorGraph force_remove_variable removes factors that use it", "[graph][edit]")
{
    auto pose = std::make_shared<PoseVariable>(10, Eigen::Matrix<double, 6, 1>::Zero());
    pose->set_constant(true);

    auto landmark_a = std::make_shared<LandmarkVariable>(11, Eigen::Vector3d(-1.0, 0.0, 5.0));
    auto landmark_b = std::make_shared<LandmarkVariable>(12, Eigen::Vector3d(0.0, 0.0, 5.0));
    auto landmark_c = std::make_shared<LandmarkVariable>(13, Eigen::Vector3d(1.0, 0.0, 5.0));

    auto make_bearing = [&pose](int factor_id, LandmarkVariable* landmark) {
        const Eigen::Vector3d p_C = pose->dcm_CW() * (landmark->pos_W() - pose->pos_W());
        return std::make_shared<BearingObservationFactor>(factor_id, pose.get(), landmark, p_C.normalized(), 1.0);
    };

    auto bearing_a = make_bearing(100, landmark_a.get());
    auto bearing_b = make_bearing(101, landmark_b.get());
    auto bearing_c = make_bearing(102, landmark_c.get());
    auto prior_a = std::make_shared<GenericPriorFactor>(200, landmark_a.get(), landmark_a->pos_W(), 1.0);
    auto prior_b = std::make_shared<GenericPriorFactor>(201, landmark_b.get(), landmark_b->pos_W(), 1.0);
    auto prior_c = std::make_shared<GenericPriorFactor>(202, landmark_c.get(), landmark_c->pos_W(), 1.0);
    auto position_prior =
        std::make_shared<PosePositionPriorFactor>(300, pose.get(), Eigen::Vector3d::Zero(), 1.0);
    auto orientation_prior =
        std::make_shared<PoseOrientationPriorFactor>(301, pose.get(), Eigen::Matrix3d::Identity(), 1.0);

    FactorGraph graph;
    graph.add_variable(pose);
    graph.add_variable(landmark_a);
    graph.add_variable(landmark_b);
    graph.add_variable(landmark_c);
    graph.add_factor(bearing_a);
    graph.add_factor(bearing_b);
    graph.add_factor(bearing_c);
    graph.add_factor(prior_a);
    graph.add_factor(prior_b);
    graph.add_factor(prior_c);
    graph.add_factor(position_prior);
    graph.add_factor(orientation_prior);
    graph.finalize_structure();
    REQUIRE(graph.num_residuals() == 24);

    graph.force_remove_variable(12);

    REQUIRE(graph.get_variable(12) == nullptr);
    REQUIRE(graph.get_variable(11) != nullptr);
    REQUIRE(graph.get_variable(13) != nullptr);
    REQUIRE(graph.get_all_variables().size() == 3);
    REQUIRE(graph.get_all_factors().size() == 6); // bearing_b and prior_b were removed
    REQUIRE_FALSE(graph.is_structure_finalized());

    graph.finalize_structure();
    REQUIRE(graph.num_values() == 6); // two remaining landmarks, the pose is constant
    REQUIRE(graph.num_residuals() == 18);

    // The edited graph must match one built from the remaining contents
    FactorGraph fresh;
    fresh.add_variable(pose);
    fresh.add_variable(landmark_a);
    fresh.add_variable(landmark_c);
    fresh.add_factor(bearing_a);
    fresh.add_factor(bearing_c);
    fresh.add_factor(prior_a);
    fresh.add_factor(prior_c);
    fresh.add_factor(position_prior);
    fresh.add_factor(orientation_prior);
    fresh.finalize_structure();

    REQUIRE(is_approx_equal(graph.compute_full_jacobian_matrix(), fresh.compute_full_jacobian_matrix(), 1e-12));
    REQUIRE(is_approx_equal(Eigen::MatrixXd(graph.compute_sparse_jacobian_matrix()),
                            Eigen::MatrixXd(fresh.compute_sparse_jacobian_matrix()), 1e-12));
    REQUIRE(is_approx_equal(graph.compute_full_residual_vector(), fresh.compute_full_residual_vector(), 1e-12));

    REQUIRE_THROWS_AS(graph.force_remove_variable(12), std::runtime_error);
}


TEST_CASE("SO(3) exponential and logarithmic maps round trip", "[SO3]")
{
    const std::vector<Eigen::Vector3d> test_omegas = {
        Eigen::Vector3d::Zero(),       Eigen::Vector3d(0.01, 0, 0),     Eigen::Vector3d(0, 0.01, 0),
        Eigen::Vector3d(0, 0, 0.01),   Eigen::Vector3d(0.1, -0.2, 0.3), Eigen::Vector3d(PI / 2, 0, 0),
        Eigen::Vector3d(0, PI / 2, 0), Eigen::Vector3d(0, 0, PI / 2),
    };

    for (const auto& omega : test_omegas) {
        Eigen::Matrix3d R = ExpMapSO3(omega);
        Eigen::Vector3d recovered = LogMapSO3(R);

        REQUIRE((omega - recovered).norm() < 1e-8);
    }
}

TEST_CASE("SO(3) ExpMap produces orthonormal matrix", "[SO3]")
{
    Eigen::Vector3d omega(0.3, -0.5, 0.2);
    Eigen::Matrix3d R = ExpMapSO3(omega);
    Eigen::Matrix3d I = R.transpose() * R;
    REQUIRE((I - Eigen::Matrix3d::Identity()).norm() < 1e-10);
    REQUIRE(std::abs(R.determinant() - 1.0) < 1e-10);
}

TEST_CASE("SO(3) ExpMap/LogMap π-rotation edge cases", "[SO3][EdgeCase]")
{
    const std::vector<Eigen::Vector3d> axis_vectors = {
        Eigen::Vector3d::UnitX(),
        Eigen::Vector3d::UnitY(),
        Eigen::Vector3d::UnitZ(),
        Eigen::Vector3d(1, 1, 1).normalized(),
    };

    for (const auto& axis : axis_vectors) {

        CAPTURE(axis);
        Eigen::Vector3d omega = PI * axis;
        Eigen::Matrix3d R = ExpMapSO3(omega);
        Eigen::Vector3d recovered = LogMapSO3(R);

        CAPTURE(omega);
        CAPTURE(R);
        CAPTURE(recovered);

        // NOTE: LogMap is only defined up to 2π, and may return the negative rotation
        // We'll check that the angle is correct, and the axis is in the right direction (up to sign)
        double original_angle = omega.norm();
        double recovered_angle = recovered.norm();

        bool negative_rotation = std::abs(recovered_angle - original_angle) < 1e-6;
        bool positive_rotation = std::abs(recovered_angle + original_angle) < 1e-6;
        bool ok = negative_rotation || positive_rotation;
        CAPTURE(original_angle);
        CAPTURE(recovered_angle);
        CAPTURE(std::abs(recovered_angle - original_angle));
        CAPTURE(std::abs(recovered_angle + original_angle));
        REQUIRE(ok);
        // REQUIRE(std::abs(recovered_angle - original_angle) < 1e-6 ||
        //         std::abs(recovered_angle + original_angle) < 1e-6);

        if (recovered_angle > 1e-8) {
            Eigen::Vector3d recovered_axis = recovered / recovered_angle;
            REQUIRE(std::abs(recovered_axis.dot(axis)) > 0.999); // cosine near 1
        }
    }
}

TEST_CASE("SO(3) near-zero rotation is stable", "[SO3][EdgeCase]")
{

    std::vector<double> test_cases{0.1, 0.01, 0.00345, 1e-5, 2e-7, 1e-10};

    for (double test_theta : test_cases) {
        Eigen::Vector3d omega(test_theta, -test_theta, test_theta);
        Eigen::Matrix3d R = ExpMapSO3(omega);
        Eigen::Vector3d recovered = LogMapSO3(R);
        CAPTURE(test_theta);
        CAPTURE(omega);
        CAPTURE(recovered);
        REQUIRE((omega - recovered).norm() < 1e-8);
    }
}

TEST_CASE("SO(3) LogMap behaves near 180 degrees", "[SO3][Singularity]")
{
    // R = rotation of 180 deg around X
    Eigen::AngleAxisd aa(PI, Eigen::Vector3d::UnitX());
    Eigen::Matrix3d R = aa.toRotationMatrix();

    Eigen::Vector3d log_result = LogMapSO3(R);
    double angle = log_result.norm();

    // Should be π, axis may be +X or -X
    bool positive_pi = std::abs(angle - PI) < 1e-6;
    bool negative_pi = std::abs(angle + PI) < 1e-6;
    bool ok = positive_pi || negative_pi;
    REQUIRE(ok);
    // REQUIRE(std::abs(angle - PI) < 1e-6 || std::abs(angle + PI) < 1e-6);

    Eigen::Vector3d axis = log_result.normalized();
    REQUIRE(std::abs(std::abs(axis.dot(Eigen::Vector3d::UnitX())) - 1.0) < 1e-6);
}


TEST_CASE("FactorGraph apply_increment", "[FactorGraph][apply_increment]")
{
    SECTION("Basic functionality with landmarks")
    {
        // Create landmark variables (linear increment behavior)
        Eigen::Vector3d landmark1_init(1.0, 2.0, 3.0);
        auto landmark1 = std::make_shared<LandmarkVariable>(1, landmark1_init);

        Eigen::Vector3d landmark2_init(5.0, -1.0, 2.0);
        auto landmark2 = std::make_shared<LandmarkVariable>(2, landmark2_init);

        // Create factor graph
        FactorGraph graph;
        graph.add_variable(landmark1);
        graph.add_variable(landmark2);
        auto prior1 = std::make_shared<GenericPriorFactor>(1, landmark1.get(), landmark1_init, 1.0);
        auto prior2 = std::make_shared<GenericPriorFactor>(2, landmark2.get(), landmark2_init, 1.0);
        graph.add_factor(prior1);
        graph.add_factor(prior2);
        graph.finalize_structure();

        // Create increment vector (landmark1: 3D, landmark2: 3D = 6D total)
        Eigen::VectorXd dx(6);
        dx << 0.1, 0.2, 0.3, // landmark1 increment
            1.0, -0.5, 0.8;  // landmark2 increment

        // Store original values
        auto original_landmark1 = landmark1->value();
        auto original_landmark2 = landmark2->value();

        // Apply increment
        graph.apply_increment(dx);

        // Check that values changed correctly (linear addition for landmarks)
        Eigen::Vector3d expected_landmark1 = original_landmark1 + dx.segment(0, 3);
        REQUIRE(is_approx_equal(landmark1->value(), expected_landmark1));

        Eigen::Vector3d expected_landmark2 = original_landmark2 + dx.segment(3, 3);
        REQUIRE(is_approx_equal(landmark2->value(), expected_landmark2));
    }

    SECTION("Constant variables are skipped")
    {
        // Create variables
        auto var1 = std::make_shared<LandmarkVariable>(1, Eigen::Vector3d(1.0, 2.0, 3.0));
        auto var2 = std::make_shared<LandmarkVariable>(2, Eigen::Vector3d(4.0, 5.0, 6.0));

        // Make var1 constant
        var1->set_constant(true);

        FactorGraph graph;
        graph.add_variable(var1);
        graph.add_variable(var2);
        auto prior = std::make_shared<GenericPriorFactor>(1, var2.get(), Eigen::Vector3d(4.0, 5.0, 6.0), 1.0);
        graph.add_factor(prior);
        graph.finalize_structure();

        // Create increment vector (only var2 contributes to num_values)
        Eigen::VectorXd dx(3);
        dx << 10.0, 20.0, 30.0;

        auto original_var1 = var1->value();
        auto original_var2 = var2->value();

        // Apply increment
        graph.apply_increment(dx);

        // var1 should be unchanged, var2 should be updated
        REQUIRE(is_approx_equal(var1->value(), original_var1));
        REQUIRE(is_approx_equal(var2->value(), original_var2 + dx));
    }

    SECTION("Error handling")
    {
        auto var = std::make_shared<LandmarkVariable>(1, Eigen::Vector3d(1.0, 2.0, 3.0));
        FactorGraph graph;
        graph.add_variable(var);

        // Test error when structure not finalized
        Eigen::VectorXd dx(3);
        dx.setZero();
        REQUIRE_THROWS(graph.apply_increment(dx));

        auto prior = std::make_shared<GenericPriorFactor>(1, var.get(), Eigen::Vector3d(1.0, 2.0, 3.0), 1.0);
        graph.add_factor(prior);
        graph.finalize_structure();

        // Test error with wrong increment size
        Eigen::VectorXd wrong_size_dx(5);
        wrong_size_dx.setZero();
        REQUIRE_THROWS(graph.apply_increment(wrong_size_dx));

        // Correct size should work
        REQUIRE_NOTHROW(graph.apply_increment(dx));
    }

    SECTION("Integration with get_variable_vector")
    {
        // Test that apply_increment is consistent with get_variable_vector
        auto landmark1 = std::make_shared<LandmarkVariable>(1, Eigen::Vector3d(1.0, 2.0, 3.0));
        auto landmark2 = std::make_shared<LandmarkVariable>(2, Eigen::Vector3d(4.0, 5.0, 6.0));

        FactorGraph graph;
        graph.add_variable(landmark1);
        graph.add_variable(landmark2);
        auto prior1 = std::make_shared<GenericPriorFactor>(1, landmark1.get(), Eigen::Vector3d(1.0, 2.0, 3.0), 1.0);
        auto prior2 = std::make_shared<GenericPriorFactor>(2, landmark2.get(), Eigen::Vector3d(4.0, 5.0, 6.0), 1.0);
        graph.add_factor(prior1);
        graph.add_factor(prior2);
        graph.finalize_structure();

        // Get initial variable vector
        Eigen::VectorXd x0 = graph.get_variable_vector();

        // Apply increment
        Eigen::VectorXd dx(6);
        dx << 0.1, 0.2, 0.3, // landmark1
            0.4, 0.5, 0.6;   // landmark2

        graph.apply_increment(dx);

        // Get updated variable vector
        Eigen::VectorXd x1 = graph.get_variable_vector();

        // Should equal initial plus increment (for landmarks this is linear)
        REQUIRE(is_approx_equal(x1, x0 + dx));
    }
}

TEST_CASE("FactorGraph ID Collision Detection", "[factor_graph][error_handling]")
{
    SECTION("Variable ID collision should throw exception")
    {
        FactorGraph graph;

        // Add first variable with ID = 1
        auto var1 = std::make_shared<LandmarkVariable>(1, Eigen::Vector3d(1.0, 2.0, 3.0));
        REQUIRE_NOTHROW(graph.add_variable(var1));

        // Try to add second variable with same ID = 1
        auto var2 = std::make_shared<LandmarkVariable>(1, Eigen::Vector3d(4.0, 5.0, 6.0));
        REQUIRE_THROWS_AS(graph.add_variable(var2), std::runtime_error);

        // Different ID should work fine
        auto var3 = std::make_shared<LandmarkVariable>(2, Eigen::Vector3d(7.0, 8.0, 9.0));
        REQUIRE_NOTHROW(graph.add_variable(var3));
    }

    SECTION("Factor ID collision should throw exception")
    {
        FactorGraph graph;

        // Set up variables
        auto pose = std::make_shared<PoseVariable>(1, Eigen::Matrix<double, 6, 1>::Zero());
        auto landmark = std::make_shared<LandmarkVariable>(2, Eigen::Vector3d(0.0, 0.0, 5.0));
        graph.add_variable(pose);
        graph.add_variable(landmark);

        // Add first factor with ID = 10
        Eigen::Vector3d bearing(0.0, 0.0, 1.0);
        auto factor1 = std::make_shared<BearingObservationFactor>(10, pose.get(), landmark.get(), bearing, 1.0);
        REQUIRE_NOTHROW(graph.add_factor(factor1));

        // Try to add second factor with same ID = 10
        auto factor2 = std::make_shared<BearingObservationFactor>(10, pose.get(), landmark.get(), bearing, 1.0);
        REQUIRE_THROWS_AS(graph.add_factor(factor2), std::runtime_error);

        // Different ID should work fine
        auto factor3 = std::make_shared<BearingObservationFactor>(11, pose.get(), landmark.get(), bearing, 1.0);
        REQUIRE_NOTHROW(graph.add_factor(factor3));
    }
}
