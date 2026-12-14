#include <catch2/catch_test_macros.hpp>
#include <Eigen/Dense>
// Random things
#include "factorama_test/test_utils.hpp"
#include "factorama/factor_graph.hpp"
#include "factorama/sparse_optimizer.hpp"
#include "factorama/random_utils.hpp"
#include "factorama/numerical_jacobian.hpp"

// Variables
#include "factorama/generic_variable.hpp"
#include "factorama/inverse_range_variable.hpp"
#include "factorama/position_variable.hpp"
#include "factorama/plane_variable.hpp"
#include "factorama/pose_2d_variable.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/rotation_variable.hpp"


// Factors
#include "factorama/bearing_observation_factor.hpp"
#include "factorama/bearing_observation_factor_2d.hpp"
#include "factorama/bearing_projection_factor_2d.hpp"
#include "factorama/coordinate_transform_factor.hpp"
#include "factorama/generic_between_factor.hpp"
#include "factorama/generic_prior_factor.hpp"
#include "factorama/inverse_range_bearing_factor.hpp"
#include "factorama/linear_velocity_factor.hpp"
#include "factorama/linear_difference_factor.hpp"
#include "factorama/trapezoidal_integration_factor.hpp"
#include "factorama/orientation_between_factor.hpp"
#include "factorama/plane_factor.hpp"
#include "factorama/plane_prior_factor.hpp"
#include "factorama/pose_2d_prior_factor.hpp"
#include "factorama/pose_2d_between_factor.hpp"
#include "factorama/pose_between_factors.hpp"
#include "factorama/pose_prior_factors.hpp"
#include "factorama/range_bearing_factor_2d.hpp"
#include "factorama/rotation_prior_factor.hpp"

using namespace factorama;


TEST_CASE("InverseRangeFactorSanityTest", "[sfm]")
{
    // Ground truth inputs
    Eigen::Vector3d origin_W(0, 0, 0);
    Eigen::Vector3d bearing_W(1, 0, 0); // looking in x direction
    double true_range = 10.0;

    // Camera pose
    Eigen::Vector3d cam_pos_W(5, 1, 0);
    Eigen::Matrix3d dcm_CW = Eigen::Matrix3d::Identity(); // no rotation
    Eigen::Matrix<double, 6, 1> tmp = Eigen::Matrix<double, 6, 1>::Zero();
    std::shared_ptr<PoseVariable> cam_pose = std::make_shared<PoseVariable>(0, tmp);
    cam_pose->set_dcm_CW(dcm_CW);
    cam_pose->set_pos_W(cam_pos_W);

    // Variable with slightly wrong inverse range
    double initial_range = 9.5;
    std::shared_ptr<InverseRangeVariable> inv_range_var =
        std::make_shared<InverseRangeVariable>(1, origin_W, bearing_W, initial_range);

    // Ground truth landmark position in W
    Eigen::Vector3d landmark_pos_W = origin_W + bearing_W.normalized() * true_range;
    Eigen::Vector3d bearing_C_gt = dcm_CW * (landmark_pos_W - cam_pos_W).normalized();

    // Construct factor
    InverseRangeBearingFactor factor(0, cam_pose.get(), inv_range_var.get(), bearing_C_gt);

    SECTION("Residual is small when guess is close")
    {
        Eigen::VectorXd res = factor.compute_residual();
        REQUIRE(res.size() == 3);
        REQUIRE(res.norm() < 0.2); // sanity check: <~ 1 deg
    }

    SECTION("Jacobian dimensions match expectations")
    {
        std::vector<Eigen::MatrixXd> jacobians;
        factor.compute_jacobians(jacobians);
        REQUIRE(jacobians.size() == 2);
        REQUIRE(jacobians[0].rows() == 3); // w.r.t pose (6)
        REQUIRE(jacobians[0].cols() == 6);
        REQUIRE(jacobians[1].rows() == 3); // w.r.t inv range (1)
        REQUIRE(jacobians[1].cols() == 1);
    }
}


TEST_CASE("PosePositionPriorFactor: dimensions and residual")
{
    Eigen::Matrix<double, 6, 1> pose_init;
    pose_init.head<3>() = Eigen::Vector3d(1.0, 2.0, 3.0); // pos_W
    pose_init.tail<3>() = Eigen::Vector3d(0.1, 0.2, 0.3); // rotvec
    auto pose = std::make_shared<PoseVariable>(0, pose_init);

    Eigen::Vector3d pos_prior(0.5, 2.0, 2.5);
    // double info_mag = 4.0;
    double sigma = 0.5;

    PosePositionPriorFactor factor(0, pose.get(), pos_prior, sigma);

    SECTION("Residual dimension is correct")
    {
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.size() == 3);
    }

    SECTION("Jacobian dimension is correct")
    {
        std::vector<Eigen::MatrixXd> jacobians;
        factor.compute_jacobians(jacobians);
        REQUIRE(jacobians.size() == 1);
        REQUIRE(jacobians[0].rows() == 3);
        REQUIRE(jacobians[0].cols() == 6);
    }

    SECTION("Residual value is correct")
    {
        Eigen::Vector3d expected = (1.0 / sigma) * (pose->pos_W() - pos_prior);
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.isApprox(expected, 1e-9));
    }
}

TEST_CASE("GenericPriorFactor: dimensions and residual with PositionVariable")
{
    Eigen::Vector3d pos_init(1.0, 2.0, 3.0);
    auto landmark = std::make_shared<PositionVariable>(42, pos_init);

    Eigen::VectorXd prior(3);
    prior << 0.5, 2.0, 2.5;

    // double info_mag = 4.0;
    double sigma = 0.5;

    GenericPriorFactor factor(0, landmark.get(), prior, sigma);

    SECTION("Residual dimension is correct")
    {
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.size() == 3);
    }

    SECTION("Jacobian dimension is correct")
    {
        std::vector<Eigen::MatrixXd> jacobians;
        factor.compute_jacobians(jacobians);
        REQUIRE(jacobians.size() == 1);
        REQUIRE(jacobians[0].rows() == 3);
        REQUIRE(jacobians[0].cols() == 3);
    }

    SECTION("Residual value is correct")
    {
        Eigen::VectorXd expected = (1.0 / sigma) * (landmark->value() - prior);
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.isApprox(expected, 1e-9));
    }
}

TEST_CASE("BearingObservationFactor: analytical Jacobian matches numerical", "[jacobian][bearing]")
{
    SECTION("Simple setup")
    {
        // Setup
        Eigen::Vector3d pos_W(0, 0, 0);
        Eigen::Vector3d rot_W(0, 0, 0); // No rotation
        Eigen::Matrix<double, 6, 1> cam_pose;
        cam_pose << pos_W, rot_W;

        auto pose = std::make_shared<PoseVariable>(0, cam_pose);
        auto landmark = std::make_shared<PositionVariable>(1, Eigen::Vector3d(1, 0, 0));

        Eigen::Vector3d bearing_C = (Eigen::Vector3d(1, 0, 0)).normalized();
        double sigma = 0.1;

        auto factor = std::make_shared<BearingObservationFactor>(0, pose.get(), landmark.get(), bearing_C, sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE(J_analytic[i]);
            CAPTURE(J_numeric[i]);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Non-identity rotation with sigma=0.05")
    {
        // Setup with significant rotation
        Eigen::Vector3d pos_W(1.5, -0.8, 0.3);
        Eigen::Vector3d rot_W(0.3, -0.2, 0.15); // Non-trivial rotation
        Eigen::Matrix<double, 6, 1> cam_pose;
        cam_pose << pos_W, rot_W;

        auto pose = std::make_shared<PoseVariable>(0, cam_pose);
        auto landmark = std::make_shared<PositionVariable>(1, Eigen::Vector3d(2.8, 1.2, 3.5));

        Eigen::Vector3d bearing_C = Eigen::Vector3d(0.6, -0.3, 0.8).normalized();
        double sigma = 0.05; // Non-unit sigma

        auto factor = std::make_shared<BearingObservationFactor>(0, pose.get(), landmark.get(), bearing_C, sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE(J_analytic[i]);
            CAPTURE(J_numeric[i]);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("SO(3) manifold mode: Different rotation with sigma=0.2")
    {
        // Setup with different rotation and sigma
        Eigen::Vector3d pos_W(-0.5, 2.1, -1.0);
        Eigen::Vector3d rot_W(-0.1, 0.4, -0.25);
        Eigen::Matrix<double, 6, 1> cam_pose;
        cam_pose << pos_W, rot_W;

        auto pose = std::make_shared<PoseVariable>(0, cam_pose);
        auto landmark = std::make_shared<PositionVariable>(1, Eigen::Vector3d(-1.2, 0.8, 4.2));

        Eigen::Vector3d bearing_C = Eigen::Vector3d(-0.4, 0.7, 0.6).normalized();
        double sigma = 0.2;

        auto factor = std::make_shared<BearingObservationFactor>(0, pose.get(), landmark.get(), bearing_C, sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }
}

TEST_CASE("InverseRangeBearingFactor: analytical Jacobian matches numerical", "[jacobian][inv_range]")
{
    SECTION("Linear mode (existing test)")
    {
        // Setup
        Eigen::Vector3d cam_pos_W(0, 0, 0);
        Eigen::Vector3d rot_W(0, 0, 0); // No rotation
        Eigen::Matrix<double, 6, 1> cam_pose;
        cam_pose << cam_pos_W, rot_W;

        auto pose = std::make_shared<PoseVariable>(0, cam_pose);

        Eigen::Vector3d bearing_W = Eigen::Vector3d(1, 1, 0).normalized();
        double range = 2.0;

        auto inv_range_var = std::make_shared<InverseRangeVariable>(1, cam_pos_W, bearing_W, range);

        Eigen::Vector3d lm_pos = cam_pos_W + range * bearing_W;
        Eigen::Matrix3d dcm_CW = pose->dcm_CW();
        Eigen::Vector3d bearing_C = dcm_CW * (lm_pos - cam_pos_W).normalized();

        double sigma = 0.1;
        auto factor = std::make_shared<InverseRangeBearingFactor>(0, pose.get(), inv_range_var.get(), bearing_C, sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("SO(3) manifold mode: Non-trivial rotation with sigma=0.08")
    {
        // Setup with significant rotation
        Eigen::Vector3d cam_pos_W(0.8, -1.2, 0.5);
        Eigen::Vector3d rot_W(0.25, -0.15, 0.3);
        Eigen::Matrix<double, 6, 1> cam_pose;
        cam_pose << cam_pos_W, rot_W;

        auto pose = std::make_shared<PoseVariable>(0, cam_pose);

        Eigen::Vector3d bearing_W = Eigen::Vector3d(0.6, 0.8, 0.1).normalized();
        double range = 3.5;

        auto inv_range_var = std::make_shared<InverseRangeVariable>(1, cam_pos_W, bearing_W, range);

        Eigen::Vector3d lm_pos = cam_pos_W + range * bearing_W;
        Eigen::Matrix3d dcm_CW = pose->dcm_CW();
        Eigen::Vector3d bearing_C = dcm_CW * (lm_pos - cam_pos_W).normalized();

        double sigma = 0.08;
        auto factor = std::make_shared<InverseRangeBearingFactor>(0, pose.get(), inv_range_var.get(), bearing_C, sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("SO(3) manifold mode: Different configuration with sigma=0.15")
    {
        // Different test configuration
        Eigen::Vector3d cam_pos_W(-0.3, 0.9, -0.6);
        Eigen::Vector3d rot_W(-0.2, 0.1, -0.35);
        Eigen::Matrix<double, 6, 1> cam_pose;
        cam_pose << cam_pos_W, rot_W;

        auto pose = std::make_shared<PoseVariable>(0, cam_pose);

        Eigen::Vector3d bearing_W = Eigen::Vector3d(-0.4, 0.5, 0.7).normalized();
        double range = 2.8;

        auto inv_range_var = std::make_shared<InverseRangeVariable>(1, cam_pos_W, bearing_W, range);

        Eigen::Vector3d lm_pos = cam_pos_W + range * bearing_W;
        Eigen::Matrix3d dcm_CW = pose->dcm_CW();
        Eigen::Vector3d bearing_C = dcm_CW * (lm_pos - cam_pos_W).normalized();

        double sigma = 0.15;
        auto factor = std::make_shared<InverseRangeBearingFactor>(0, pose.get(), inv_range_var.get(), bearing_C, sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }
}


TEST_CASE("PoseOrientationBetweenFactor residual and jacobian numeric check", "[PoseOrientationBetweenFactor][numeric]")
{
    SECTION("Basic configuration (existing test)")
    {
        // Setup two camera poses with identity and 90deg rotation about Z
        Eigen::Matrix3d R1 = Eigen::Matrix3d::Identity();
        Eigen::Matrix3d R2;
        R2 = Eigen::AngleAxisd(PI / 2, Eigen::Vector3d::UnitZ());

        auto pose1 = std::make_shared<PoseVariable>(1, Eigen::Vector3d::Zero(), R1);
        auto pose2 = std::make_shared<PoseVariable>(2, Eigen::Vector3d::Zero(), R2);

        // Initial extrinsic rotation guess - identity
        auto extrinsic = std::make_shared<RotationVariable>(3, Eigen::Matrix3d::Identity());

        PoseOrientationBetweenFactor factor(0, pose1.get(), pose2.get(), extrinsic.get());

        // Compute residual
        Eigen::VectorXd residual = factor.compute_residual();

        INFO("Residual vector: " << residual.transpose());

        // Residual norm should be non-negative and finite
        REQUIRE(std::isfinite(residual.norm()));
        REQUIRE(residual.size() == 3);

        // Numeric Jacobian check for each variable
        std::vector<Variable *> vars = factor.variables();
        std::vector<Eigen::MatrixXd> analytic_jacs(3);
        factor.compute_jacobians(analytic_jacs);

        REQUIRE(analytic_jacs.size() == vars.size());
        std::vector<Eigen::MatrixXd> numeric_jacs;
        ComputeNumericalJacobians(factor, numeric_jacs);

        for (size_t i = 0; i < vars.size(); ++i) {

            INFO("Variable " << i << " analytic jacobian:\n" << analytic_jacs[i]);
            INFO("Variable " << i << " numeric jacobian:\n" << numeric_jacs[i]);

            // Compare numeric and analytic Jacobians element-wise
            CAPTURE(analytic_jacs[i]);
            CAPTURE(numeric_jacs[i]);

            double total_diff = (analytic_jacs[i] - numeric_jacs[i]).array().abs().sum();
            CAPTURE(total_diff);

            REQUIRE(is_approx_equal(analytic_jacs[i], numeric_jacs[i], 1e-6));
        }
    }

    SECTION("SO(3) manifold mode: Non-trivial rotations with sigma=0.75")
    {
        // Setup two poses with different rotations
        Eigen::Vector3d pos1_W(1.0, 0.5, 0.2);
        Eigen::Vector3d rot1_W(0.1, -0.2, 0.15);
        Eigen::Matrix<double, 6, 1> pose1_vec;
        pose1_vec << pos1_W, rot1_W;
        auto pose1 = std::make_shared<PoseVariable>(0, pose1_vec);

        Eigen::Vector3d pos2_W(1.2, 0.8, 0.3);
        Eigen::Vector3d rot2_W(0.05, 0.25, 0.18);
        Eigen::Matrix<double, 6, 1> pose2_vec;
        pose2_vec << pos2_W, rot2_W;
        auto pose2 = std::make_shared<PoseVariable>(1, pose2_vec);

        // Extrinsic rotation between sensor frames
        Eigen::Vector3d extrinsic_rot_vec(0.02, 0.03, -0.01);
        Eigen::Matrix3d extrinsic_rot = ExpMapSO3(extrinsic_rot_vec);
        auto extrinsic_var = std::make_shared<RotationVariable>(2, extrinsic_rot);

        double sigma = 0.75;
        auto factor =
            std::make_shared<PoseOrientationBetweenFactor>(0, pose1.get(), pose2.get(), extrinsic_var.get(), sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        // This should pass since PoseOrientationBetweenFactor uses numerical jacobians
        for (size_t i = 0; i < J_analytic.size(); ++i) {

            CAPTURE(i);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-4); // Looser tolerance for numerical vs numerical
        }
    }

    SECTION("SO(3) manifold mode: Different configuration with sigma=0.12")
    {
        // Different test configuration
        Eigen::Vector3d pos1_W(-0.5, 1.2, -0.3);
        Eigen::Vector3d rot1_W(-0.08, 0.12, -0.05);
        Eigen::Matrix<double, 6, 1> pose1_vec;
        pose1_vec << pos1_W, rot1_W;
        auto pose1 = std::make_shared<PoseVariable>(0, pose1_vec);

        Eigen::Vector3d pos2_W(-0.2, 1.5, -0.1);
        Eigen::Vector3d rot2_W(-0.1, 0.08, -0.02);
        Eigen::Matrix<double, 6, 1> pose2_vec;
        pose2_vec << pos2_W, rot2_W;
        auto pose2 = std::make_shared<PoseVariable>(1, pose2_vec);

        // Different extrinsic rotation
        Eigen::Vector3d extrinsic_rot_vec(-0.015, 0.025, 0.008);
        Eigen::Matrix3d extrinsic_rot = ExpMapSO3(extrinsic_rot_vec);
        auto extrinsic_var = std::make_shared<RotationVariable>(2, extrinsic_rot);

        double sigma = 0.12;
        auto factor =
            std::make_shared<PoseOrientationBetweenFactor>(0, pose1.get(), pose2.get(), extrinsic_var.get(), sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        // This should pass since PoseOrientationBetweenFactor uses numerical jacobians
        for (size_t i = 0; i < J_analytic.size(); ++i) {
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-4); // Looser tolerance for numerical vs numerical
        }
    }
}


TEST_CASE("GenericBetweenFactor residuals and jacobians with PositionVariable", "[GenericBetweenFactor]")
{
    using namespace factorama;

    auto make_landmark = [](int id, const Eigen::Vector3d& pos) {
        auto l = std::make_shared<PositionVariable>(id, pos);
        l->set_constant(false);
        return l;
    };

    SECTION("Exact match should yield zero residual")
    {
        auto a = make_landmark(0, Eigen::Vector3d(1.0, 2.0, 3.0));
        auto b = make_landmark(1, Eigen::Vector3d(4.0, 6.0, 9.0));
        Eigen::Vector3d expected_vec = b->value() - a->value();
        auto expected = std::make_shared<GenericVariable>(42, expected_vec);
        expected->set_constant(true);

        GenericBetweenFactor factor(42, a.get(), b.get(), expected.get());

        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(is_approx_equal(residual, Eigen::Vector3d::Zero(), precision_tol));

        std::vector<Eigen::MatrixXd> J;
        factor.compute_jacobians(J);
        REQUIRE(J.size() == 3);
        REQUIRE(is_approx_equal(J[0], -Eigen::Matrix3d::Identity(), precision_tol));
        REQUIRE(is_approx_equal(J[1], Eigen::Matrix3d::Identity(), precision_tol));
        REQUIRE(J[2].size() == 0); // expected is constant
    }

    SECTION("Offset between landmarks with zero expected")
    {
        auto a = make_landmark(2, Eigen::Vector3d(0.0, 0.0, 0.0));
        auto b = make_landmark(3, Eigen::Vector3d(1.0, -2.0, 3.0));
        Eigen::Vector3d expected_vec(0.0, 0.0, 0.0); // Expecting zero offset
        auto expected = std::make_shared<GenericVariable>(43, expected_vec);
        expected->set_constant(true);
        double sigma = 1.0;

        GenericBetweenFactor factor(43, a.get(), b.get(), expected.get(), sigma);

        Eigen::VectorXd residual = factor.compute_residual();
        Eigen::Vector3d expected_residual = b->value() - a->value();
        REQUIRE(is_approx_equal(residual, expected_residual, precision_tol));

        std::vector<Eigen::MatrixXd> J;
        factor.compute_jacobians(J);
        REQUIRE(J.size() == 3);
        REQUIRE(is_approx_equal(J[0], -Eigen::Matrix3d::Identity(), precision_tol));
        REQUIRE(is_approx_equal(J[1], Eigen::Matrix3d::Identity(), precision_tol));
        REQUIRE(J[2].size() == 0); // expected is constant
    }

    SECTION("Residual scaled by sigma")
    {
        auto a = make_landmark(4, Eigen::Vector3d(1.0, 1.0, 1.0));
        auto b = make_landmark(5, Eigen::Vector3d(2.0, 2.0, 2.0));
        Eigen::Vector3d expected_vec(0.0, 0.0, 0.0);
        auto expected = std::make_shared<GenericVariable>(44, expected_vec);
        expected->set_constant(true);

        double sigma = 0.5; // weight = 2.0
        GenericBetweenFactor factor(44, a.get(), b.get(), expected.get(), sigma);

        Eigen::VectorXd residual = factor.compute_residual();
        Eigen::Vector3d expected_residual = 2.0 * (b->value() - a->value());
        REQUIRE(is_approx_equal(residual, expected_residual, precision_tol));

        std::vector<Eigen::MatrixXd> J;
        factor.compute_jacobians(J);
        REQUIRE(J.size() == 3);
        REQUIRE(is_approx_equal(J[0], -2.0 * Eigen::Matrix3d::Identity(), precision_tol));
        REQUIRE(is_approx_equal(J[1], 2.0 * Eigen::Matrix3d::Identity(), precision_tol));
        REQUIRE(J[2].size() == 0); // expected is constant
    }

    SECTION("Skip Jacobian for constant variable A")
    {
        auto a = make_landmark(6, Eigen::Vector3d(1.0, 2.0, 3.0));
        auto b = make_landmark(7, Eigen::Vector3d(2.0, 3.0, 4.0));
        a->set_constant(true);
        auto expected = std::make_shared<GenericVariable>(45, Eigen::Vector3d::Zero());
        expected->set_constant(true);

        GenericBetweenFactor factor(45, a.get(), b.get(), expected.get());

        std::vector<Eigen::MatrixXd> J;
        factor.compute_jacobians(J);
        REQUIRE(J.size() == 3);
        REQUIRE(J[0].size() == 0); // Should be skipped
        REQUIRE(is_approx_equal(J[1], Eigen::Matrix3d::Identity(), precision_tol));
        REQUIRE(J[2].size() == 0); // expected is constant
    }

    SECTION("Skip Jacobian for constant variable B")
    {
        auto a = make_landmark(8, Eigen::Vector3d(1.0, 2.0, 3.0));
        auto b = make_landmark(9, Eigen::Vector3d(4.0, 5.0, 6.0));
        b->set_constant(true);
        auto expected = std::make_shared<GenericVariable>(46, Eigen::Vector3d(1.0, 2.0, 3.0));
        expected->set_constant(true);

        GenericBetweenFactor factor(46, a.get(), b.get(), expected.get());

        std::vector<Eigen::MatrixXd> J;
        factor.compute_jacobians(J);
        REQUIRE(J.size() == 3);
        REQUIRE(is_approx_equal(J[0], -Eigen::Matrix3d::Identity(), precision_tol));
        REQUIRE(J[1].size() == 0); // Should be skipped
        REQUIRE(J[2].size() == 0); // expected is constant
    }
}

TEST_CASE("PosePositionBetweenFactor computes correct residuals and jacobians")
{
    using namespace factorama;

    // Pose A at (0,0,0), identity rotation
    auto pose_a = std::make_shared<PoseVariable>(0, Eigen::Vector3d(0, 0, 0), Eigen::Matrix3d::Identity());

    // Pose B at (1,2,3), identity rotation
    auto pose_b = std::make_shared<PoseVariable>(1, Eigen::Vector3d(1, 2, 3), Eigen::Matrix3d::Identity());

    // Measured relative offset from A to B
    Eigen::Vector3d measured_vec(1, 2, 3);
    auto measured = std::make_shared<GenericVariable>(100, measured_vec);
    measured->set_constant(true);

    // --------------------------
    SECTION("Residual is zero when measurement matches")
    {
        PosePositionBetweenFactor factor(100, pose_a.get(), pose_b.get(), measured.get(), 1.0);
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(is_approx_equal(residual, Eigen::Vector3d::Zero()));
    }

    // --------------------------
    SECTION("Residual is non-zero with offset mismatch")
    {
        Eigen::Vector3d measured_vec2(1, 2, 3); // expected delta
        auto measured2 = std::make_shared<GenericVariable>(101, measured_vec2);
        measured2->set_constant(true);

        // Perturb pose B
        pose_b->set_pos_W(Eigen::Vector3d(2, 1, 4)); // actual delta is (2,1,4)

        PosePositionBetweenFactor factor(101, pose_a.get(), pose_b.get(), measured2.get(), 1.0);
        Eigen::VectorXd residual = factor.compute_residual();

        Eigen::Vector3d expected_residual = Eigen::Vector3d(2, 1, 4) - measured_vec2; // (1,-1,1)
        REQUIRE(is_approx_equal(residual, expected_residual));
    }

    // --------------------------
    SECTION("Jacobian structure and sign are correct")
    {
        PosePositionBetweenFactor factor(102, pose_a.get(), pose_b.get(), measured.get(), 1.0);

        std::vector<Eigen::MatrixXd> J;
        factor.compute_jacobians(J);

        REQUIRE(J.size() == 3);
        REQUIRE(J[0].rows() == 3);
        REQUIRE(J[0].cols() == 6);
        REQUIRE(J[1].rows() == 3);
        REQUIRE(J[1].cols() == 6);

        Eigen::MatrixXd expected_Ja = Eigen::MatrixXd::Zero(3, 6);
        expected_Ja.block<3, 3>(0, 0) = -Eigen::Matrix3d::Identity();
        Eigen::MatrixXd expected_Jb = Eigen::MatrixXd::Zero(3, 6);
        expected_Jb.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();

        REQUIRE(is_approx_equal(J[0], expected_Ja));
        REQUIRE(is_approx_equal(J[1], expected_Jb));
        REQUIRE(J[2].size() == 0); // measured is constant
    }

    // --------------------------
    SECTION("Jacobian respects constant variables")
    {
        pose_a->set_constant(true);
        PosePositionBetweenFactor factor(103, pose_a.get(), pose_b.get(), measured.get(), 1.0);

        std::vector<Eigen::MatrixXd> J;
        factor.compute_jacobians(J);

        REQUIRE(J.size() == 3);
        REQUIRE(J[0].size() == 0); // Empty matrix for constant
        REQUIRE(J[1].rows() == 3);
        REQUIRE(J[1].cols() == 6);
        REQUIRE(J[2].size() == 0); // measured is constant
    }

    // --------------------------
    SECTION("Residual and Jacobians respect sigma weight")
    {
        double sigma = 2.0;
        PosePositionBetweenFactor factor(104, pose_a.get(), pose_b.get(), measured.get(), sigma);

        Eigen::VectorXd residual = factor.compute_residual();
        double expected_scale = 1.0 / sigma;
        REQUIRE(is_approx_equal(residual, expected_scale * (pose_b->pos_W() - pose_a->pos_W() - measured->value())));

        std::vector<Eigen::MatrixXd> J;
        factor.compute_jacobians(J);

        Eigen::MatrixXd expected_Ja = Eigen::MatrixXd::Zero(3, 6);
        expected_Ja.block<3, 3>(0, 0) = -expected_scale * Eigen::Matrix3d::Identity();
        Eigen::MatrixXd expected_Jb = Eigen::MatrixXd::Zero(3, 6);
        expected_Jb.block<3, 3>(0, 0) = expected_scale * Eigen::Matrix3d::Identity();

        REQUIRE(is_approx_equal(J[0], expected_Ja));
        REQUIRE(is_approx_equal(J[1], expected_Jb));
        REQUIRE(J[2].size() == 0); // measured is constant
    }
}

TEST_CASE("PosePositionPriorFactor: comprehensive behavior tests", "[prior][position]")
{
    SECTION("Basic residual and jacobian computation")
    {
        // Setup pose with non-zero position and rotation
        Eigen::Matrix<double, 6, 1> pose_init;
        pose_init << 2.0, 1.5, -0.5, 0.1, 0.2, 0.3;
        auto pose = std::make_shared<PoseVariable>(0, pose_init);

        Eigen::Vector3d pos_prior(1.0, 2.0, 0.0);
        double sigma = 0.2;

        PosePositionPriorFactor factor(0, pose.get(), pos_prior, sigma);

        // Check residual
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.size() == 3);

        Eigen::Vector3d expected_residual = (1.0 / sigma) * (pose->pos_W() - pos_prior);
        REQUIRE(is_approx_equal(residual, expected_residual, precision_tol));

        // Check Jacobian
        std::vector<Eigen::MatrixXd> jacobians;
        factor.compute_jacobians(jacobians);
        REQUIRE(jacobians.size() == 1);
        REQUIRE(jacobians[0].rows() == 3);
        REQUIRE(jacobians[0].cols() == 6);

        // Expected Jacobian: derivative of position residual w.r.t. pose
        Eigen::MatrixXd expected_J = Eigen::MatrixXd::Zero(3, 6);
        expected_J.block<3, 3>(0, 0) = (1.0 / sigma) * Eigen::Matrix3d::Identity();
        REQUIRE(is_approx_equal(jacobians[0], expected_J, precision_tol));
    }

    SECTION("Zero residual for exact position match")
    {
        Eigen::Vector3d pos_exact(3.0, -1.0, 2.5);
        Eigen::Matrix<double, 6, 1> pose_init;
        pose_init << pos_exact, 0.0, 0.0, 0.0; // position matches exactly
        auto pose = std::make_shared<PoseVariable>(0, pose_init);

        PosePositionPriorFactor factor(0, pose.get(), pos_exact, 1.0);

        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(is_approx_equal(residual, Eigen::Vector3d::Zero(), precision_tol));
    }

    SECTION("Different sigma values affect residual and jacobian scaling")
    {
        Eigen::Matrix<double, 6, 1> pose_init;
        pose_init << 1.0, 1.0, 1.0, 0.0, 0.0, 0.0;
        auto pose = std::make_shared<PoseVariable>(0, pose_init);

        Eigen::Vector3d pos_prior(0.0, 0.0, 0.0);

        // Test different sigma values
        std::vector<double> sigma_values = {0.1, 1.0, 2.0, 5.0};

        for (double sigma : sigma_values) {
            PosePositionPriorFactor factor(0, pose.get(), pos_prior, sigma);

            Eigen::VectorXd residual = factor.compute_residual();
            double expected_scale = 1.0 / sigma;
            Eigen::Vector3d expected_residual = expected_scale * (pose->pos_W() - pos_prior);

            REQUIRE(is_approx_equal(residual, expected_residual, precision_tol));

            // Check Jacobian scaling
            std::vector<Eigen::MatrixXd> jacobians;
            factor.compute_jacobians(jacobians);

            Eigen::MatrixXd expected_J = Eigen::MatrixXd::Zero(3, 6);
            expected_J.block<3, 3>(0, 0) = expected_scale * Eigen::Matrix3d::Identity();
            REQUIRE(is_approx_equal(jacobians[0], expected_J, precision_tol));
        }
    }

    SECTION("Constant pose variable handling")
    {
        Eigen::Matrix<double, 6, 1> pose_init;
        pose_init << 1.0, 2.0, 3.0, 0.0, 0.0, 0.0;
        auto pose = std::make_shared<PoseVariable>(0, pose_init);
        pose->set_constant(true);

        Eigen::Vector3d pos_prior(0.0, 0.0, 0.0);
        PosePositionPriorFactor factor(0, pose.get(), pos_prior, 1.0);

        // Residual should still be computed
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.size() == 3);
        REQUIRE(is_approx_equal(residual, pose->pos_W() - pos_prior, precision_tol));

        // Jacobian should be empty for constant variables
        std::vector<Eigen::MatrixXd> jacobians;
        factor.compute_jacobians(jacobians);
        REQUIRE(jacobians.size() == 1);
        REQUIRE(jacobians[0].size() == 0);
    }
}

TEST_CASE("PosePositionPriorFactor: analytical vs numerical Jacobians", "[prior][position][jacobian]")
{
    // Setup
    Eigen::Matrix<double, 6, 1> pose_init;
    pose_init << 2.0, -1.0, 0.5, 0.1, 0.2, 0.3;
    auto pose = std::make_shared<PoseVariable>(0, pose_init);

    Eigen::Vector3d pos_prior(1.0, 0.0, 1.0);
    double sigma = 0.5;

    auto factor = std::make_shared<PosePositionPriorFactor>(0, pose.get(), pos_prior, sigma);

    std::vector<Eigen::MatrixXd> J_analytic;
    std::vector<Eigen::MatrixXd> J_numeric;

    factor->compute_jacobians(J_analytic);
    ComputeNumericalJacobians(*factor, J_numeric);

    REQUIRE(J_analytic.size() == J_numeric.size());
    REQUIRE(J_analytic.size() == 1);

    REQUIRE(J_analytic[0].rows() == J_numeric[0].rows());
    REQUIRE(J_analytic[0].cols() == J_numeric[0].cols());
    REQUIRE(J_analytic[0].rows() == 3);
    REQUIRE(J_analytic[0].cols() == 6);

    // Compare analytical vs numerical
    REQUIRE((J_analytic[0] - J_numeric[0]).norm() < 1e-6);
}

TEST_CASE("PoseOrientationPriorFactor: analytical vs numerical Jacobians", "[prior][orientation][jacobian]")
{
    // Setup
    Eigen::Matrix<double, 6, 1> pose_init;
    pose_init << 1.0, 2.0, 3.0, 0.15, -0.1, 0.25;
    auto pose = std::make_shared<PoseVariable>(0, pose_init);

    Eigen::Vector3d rot_prior(0.1, 0.0, 0.2);
    Eigen::Matrix3d dcm_prior = ExpMapSO3(rot_prior);
    double sigma = 0.3;

    auto factor = std::make_shared<PoseOrientationPriorFactor>(0, pose.get(), dcm_prior, sigma);

    std::vector<Eigen::MatrixXd> J_analytic;
    std::vector<Eigen::MatrixXd> J_numeric;

    factor->compute_jacobians(J_analytic);
    ComputeNumericalJacobians(*factor, J_numeric);

    REQUIRE(J_analytic.size() == J_numeric.size());
    REQUIRE(J_analytic.size() == 1);

    REQUIRE(J_analytic[0].rows() == J_numeric[0].rows());
    REQUIRE(J_analytic[0].cols() == J_numeric[0].cols());
    REQUIRE(J_analytic[0].rows() == 3);
    REQUIRE(J_analytic[0].cols() == 6);

    // Compare analytical vs numerical
    Eigen::MatrixXd diff = J_analytic[0] - J_numeric[0];
    double diff_norm = diff.norm();

    if (diff_norm >= 1e-6) {
        std::cout << "\nPoseOrientationPriorFactor Jacobian diff (norm: " << diff_norm << "):\n" << diff << std::endl;
        std::cout << "Analytical Jacobian:\n" << J_analytic[0] << std::endl;
        std::cout << "Numerical Jacobian:\n" << J_numeric[0] << std::endl;
        std::cout << "pose rotation: " << pose->rot_CW().transpose() << std::endl;
        std::cout << "rot_prior: " << rot_prior.transpose() << std::endl;
    }

    REQUIRE(diff_norm < 1e-6);
}


// ============================================================================
// BearingProjectionFactor2D Tests
// ============================================================================

TEST_CASE("BearingProjectionFactor2D: Basic functionality and residual computation",
          "[bearing_projection_2d][residual]")
{
    // Setup: camera at origin, looking down +Z axis
    Eigen::Matrix<double, 6, 1> pose_vec = Eigen::Matrix<double, 6, 1>::Zero();
    auto pose = std::make_shared<PoseVariable>(1, pose_vec);

    // Landmark at (1, 0, 5) - offset to the right
    Eigen::Vector3d landmark_pos(1.0, 0.0, 5.0);
    auto landmark = std::make_shared<PositionVariable>(2, landmark_pos);

    // Perfect bearing measurement pointing toward the landmark
    Eigen::Vector3d bearing_k(1.0, 0.0, 5.0);
    bearing_k.normalize();

    SECTION("Perfect measurement should give near-zero residual")
    {
        auto factor = std::make_shared<BearingProjectionFactor2D>(0, pose.get(), landmark.get(), bearing_k, 1.0);

        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.size() == 2);
        REQUIRE(residual.norm() < precision_tol);
    }

    SECTION("Misaligned measurement should give non-zero residual")
    {
        // Introduce bearing error
        Eigen::Vector3d wrong_bearing(0.0, 0.0, 1.0); // straight ahead instead of angled
        auto factor = std::make_shared<BearingProjectionFactor2D>(0, pose.get(), landmark.get(), wrong_bearing, 1.0);

        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.size() == 2);
        REQUIRE(residual.norm() > 1e-6); // Should be significantly non-zero
    }

    SECTION("Weight scaling works correctly")
    {
        double sigma = 0.5;
        double expected_weight = 1.0 / sigma;
        auto factor = std::make_shared<BearingProjectionFactor2D>(0, pose.get(), landmark.get(), bearing_k, sigma);

        REQUIRE(std::abs(std::get<double>(factor->noise_weight()) - expected_weight) < precision_tol);

        // Residual should be scaled by weight
        Eigen::Vector3d wrong_bearing(0.0, 0.0, 1.0);
        auto factor_wrong =
            std::make_shared<BearingProjectionFactor2D>(0, pose.get(), landmark.get(), wrong_bearing, sigma);
        Eigen::VectorXd weighted_residual = factor_wrong->compute_residual();

        // Compare with unit weight version
        auto factor_unit =
            std::make_shared<BearingProjectionFactor2D>(0, pose.get(), landmark.get(), wrong_bearing, 1.0);
        Eigen::VectorXd unit_residual = factor_unit->compute_residual();

        Eigen::VectorXd expected_weighted = expected_weight * unit_residual;
        REQUIRE(is_approx_equal(weighted_residual, expected_weighted, precision_tol));
    }
}

TEST_CASE("BearingProjectionFactor2D: Jacobian accuracy against numerical differentiation",
          "[bearing_projection_2d][jacobian]")
{
    // Setup with non-trivial pose and landmark positions
    Eigen::Matrix<double, 6, 1> pose_vec;
    pose_vec << 0.5, -0.3, 0.2, 0.1, -0.05, 0.15; // [tx, ty, tz, rx, ry, rz]
    auto pose = std::make_shared<PoseVariable>(1, pose_vec);

    Eigen::Vector3d landmark_pos(2.0, 1.5, 4.0);
    auto landmark = std::make_shared<PositionVariable>(2, landmark_pos);

    // Bearing measurement with some reasonable direction
    Eigen::Vector3d bearing_k(0.3, 0.4, 0.8);
    bearing_k.normalize();

    auto factor = std::make_shared<BearingProjectionFactor2D>(0, pose.get(), landmark.get(), bearing_k, 1.0);

    SECTION("Analytic vs numerical Jacobians should match")
    {
        // Compute analytic Jacobians
        std::vector<Eigen::MatrixXd> analytic_jacobians;
        factor->compute_jacobians(analytic_jacobians);

        // Compute numerical Jacobians
        std::vector<Eigen::MatrixXd> numerical_jacobians;
        ComputeNumericalJacobians(*factor, numerical_jacobians, 1e-6);

        REQUIRE(analytic_jacobians.size() == 2);
        REQUIRE(numerical_jacobians.size() == 2);

        // Check pose Jacobian (2x6)
        REQUIRE(analytic_jacobians[0].rows() == 2);
        REQUIRE(analytic_jacobians[0].cols() == 6);
        REQUIRE(numerical_jacobians[0].rows() == 2);
        REQUIRE(numerical_jacobians[0].cols() == 6);

        for (int i = 0; i < analytic_jacobians[0].rows(); ++i) {
            for (int j = 0; j < analytic_jacobians[0].cols(); ++j) {
                REQUIRE(std::abs(analytic_jacobians[0](i, j) - numerical_jacobians[0](i, j)) < 1e-6);
            }
        }

        // Check landmark Jacobian (2x3)
        REQUIRE(analytic_jacobians[1].rows() == 2);
        REQUIRE(analytic_jacobians[1].cols() == 3);
        REQUIRE(numerical_jacobians[1].rows() == 2);
        REQUIRE(numerical_jacobians[1].cols() == 3);

        for (int i = 0; i < analytic_jacobians[1].rows(); ++i) {
            for (int j = 0; j < analytic_jacobians[1].cols(); ++j) {
                REQUIRE(std::abs(analytic_jacobians[1](i, j) - numerical_jacobians[1](i, j)) < 1e-6);
            }
        }
    }

    SECTION("Multiple random configurations should all pass Jacobian test")
    {
        // Test several random configurations to ensure robustness
        for (int test_idx = 0; test_idx < 5; ++test_idx) {
            // Random pose
            Eigen::Matrix<double, 6, 1> rand_pose = Eigen::Matrix<double, 6, 1>::Random() * 0.5;
            pose->set_value_from_vector(rand_pose);

            // Random landmark (keep reasonable distance from camera)
            Eigen::Vector3d rand_landmark = Eigen::Vector3d::Random() * 2.0 + Eigen::Vector3d(0, 0, 3);
            landmark->set_pos_W(rand_landmark);

            // Compute Jacobians
            std::vector<Eigen::MatrixXd> analytic_jac, numerical_jac;
            factor->compute_jacobians(analytic_jac);
            ComputeNumericalJacobians(*factor, numerical_jac, 1e-6);

            // Check agreement
            for (int i = 0; i < 2; ++i) {
                for (int r = 0; r < analytic_jac[i].rows(); ++r) {
                    for (int c = 0; c < analytic_jac[i].cols(); ++c) {
                        double diff = std::abs(analytic_jac[i](r, c) - numerical_jac[i](r, c));
                        REQUIRE(diff < 1e-5);
                    }
                }
            }
        }
    }
}

TEST_CASE("BearingProjectionFactor2D: Edge case handling for small alpha", "[bearing_projection_2d][edge_cases]")
{
    // Setup where landmark is behind or very close to the camera
    Eigen::Matrix<double, 6, 1> pose_vec = Eigen::Matrix<double, 6, 1>::Zero();
    auto pose = std::make_shared<PoseVariable>(1, pose_vec);

    SECTION("Landmark behind camera (negative alpha)")
    {
        // Landmark behind the camera
        Eigen::Vector3d landmark_pos(0.0, 0.0, -2.0);
        auto landmark = std::make_shared<PositionVariable>(2, landmark_pos);

        // Bearing pointing forward (but landmark is behind)
        Eigen::Vector3d bearing_k(0.0, 0.0, 1.0);

        double eps = 1e-6;
        auto factor = std::make_shared<BearingProjectionFactor2D>(0, pose.get(), landmark.get(), bearing_k, 1.0, eps);

        // Should return large residual and not crash
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.size() == 2);
        REQUIRE(residual.norm() > 1.0); // Should be large

        // Jacobians should be zero/small
        std::vector<Eigen::MatrixXd> jacobians;
        factor->compute_jacobians(jacobians);
        REQUIRE(jacobians.size() == 2);
        REQUIRE(jacobians[0].norm() < 1e-3); // Should be near zero
        REQUIRE(jacobians[1].norm() < 1e-3); // Should be near zero
    }

    SECTION("Landmark very close to camera (small positive alpha)")
    {
        // Landmark very close but slightly in front
        Eigen::Vector3d landmark_pos(0.0, 0.0, 1e-8);
        auto landmark = std::make_shared<PositionVariable>(2, landmark_pos);

        Eigen::Vector3d bearing_k(0.0, 0.0, 1.0);

        double eps = 1e-6;
        auto factor = std::make_shared<BearingProjectionFactor2D>(0, pose.get(), landmark.get(), bearing_k, 1.0, eps);

        // Should handle gracefully
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.size() == 2);
        REQUIRE(std::isfinite(residual.norm())); // Should not be NaN/inf

        std::vector<Eigen::MatrixXd> jacobians;
        REQUIRE_NOTHROW(factor->compute_jacobians(jacobians));
    }
}

TEST_CASE("BearingProjectionFactor2D: Integration test with optimization convergence",
          "[bearing_projection_2d][integration]")
{
    // Setup initial guess with some error
    Eigen::Matrix<double, 6, 1> initial_pose;
    initial_pose << 0.1, -0.05, 0.02, 0.03, -0.01, 0.04; // small errors
    auto pose = std::make_shared<PoseVariable>(1, initial_pose);

    // True landmark position
    Eigen::Vector3d true_landmark(1.5, 1.0, 4.0);
    // Initial landmark guess with error
    Eigen::Vector3d initial_landmark = true_landmark + Eigen::Vector3d(0.2, -0.1, 0.3);
    auto landmark = std::make_shared<PositionVariable>(2, initial_landmark);

    // Generate "measurement" from true values
    Eigen::Matrix<double, 6, 1> true_pose = Eigen::Matrix<double, 6, 1>::Zero();
    auto true_pose_var = std::make_shared<PoseVariable>(999, true_pose); // temporary for measurement generation

    // Compute expected bearing from true pose to true landmark
    Eigen::Vector3d delta_W = true_landmark - true_pose_var->pos_W();
    Eigen::Vector3d bearing_C_true = true_pose_var->dcm_CW() * delta_W;
    bearing_C_true.normalize();

    // Create factor with this "perfect" measurement
    auto factor = std::make_shared<BearingProjectionFactor2D>(0, pose.get(), landmark.get(), bearing_C_true, 0.1);

    SECTION("Single iteration should reduce residual")
    {
        // Compute initial residual
        Eigen::VectorXd initial_residual = factor->compute_residual();
        double initial_cost = 0.5 * initial_residual.squaredNorm();

        // Compute Jacobians for Gauss-Newton step
        std::vector<Eigen::MatrixXd> jacobians;
        factor->compute_jacobians(jacobians);

        // Simple Gauss-Newton step (assuming single factor)
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(9, 9); // 6 (pose) + 3 (landmark)
        Eigen::VectorXd b = Eigen::VectorXd::Zero(9);

        // Accumulate pose contribution
        if (jacobians[0].size() > 0) {
            H.block<6, 6>(0, 0) += jacobians[0].transpose() * jacobians[0];
            b.segment<6>(0) += jacobians[0].transpose() * initial_residual;
        }

        // Accumulate landmark contribution
        if (jacobians[1].size() > 0) {
            H.block<3, 3>(6, 6) += jacobians[1].transpose() * jacobians[1];
            b.segment<3>(6) += jacobians[1].transpose() * initial_residual;
        }

        // Cross terms
        if (jacobians[0].size() > 0 && jacobians[1].size() > 0) {
            H.block<6, 3>(0, 6) += jacobians[0].transpose() * jacobians[1];
            H.block<3, 6>(6, 0) += jacobians[1].transpose() * jacobians[0];
        }

        // Solve for increment
        Eigen::VectorXd dx = H.ldlt().solve(-b);

        // Apply increments
        if (jacobians[0].size() > 0) {
            pose->apply_increment(dx.segment<6>(0));
        }
        if (jacobians[1].size() > 0) {
            landmark->apply_increment(dx.segment<3>(6));
        }

        // Check that cost decreased
        Eigen::VectorXd final_residual = factor->compute_residual();
        double final_cost = 0.5 * final_residual.squaredNorm();

        REQUIRE(final_cost < initial_cost);
        REQUIRE(final_residual.norm() < initial_residual.norm());
    }
}

// ============================================================================
// LinearVelocityFactor Tests
// ============================================================================

TEST_CASE("LinearVelocityFactor: residual computation", "[linear_velocity]")
{
    // var1 at origin, var2 at (2,4,6), dt=2, velocity should be (1,2,3)
    auto var1 = std::make_shared<GenericVariable>(0, Eigen::Vector3d(0, 0, 0));
    auto var2 = std::make_shared<GenericVariable>(1, Eigen::Vector3d(2, 4, 6));
    auto vel_var = std::make_shared<GenericVariable>(2, Eigen::Vector3d(0.5, 1.0, 1.5)); // wrong velocity

    double dt = 2.0;
    LinearVelocityFactor factor(0, var1.get(), var2.get(), vel_var.get(), dt, 1.0);

    Eigen::VectorXd residual = factor.compute_residual();
    // residual = (var2 - var1) - vel*dt = (2,4,6) - (1,2,3) = (1,2,3)
    REQUIRE(is_approx_equal(residual, Eigen::Vector3d(1, 2, 3), precision_tol));
}

TEST_CASE("LinearVelocityFactor: sigma/weight behavior", "[linear_velocity]")
{
    auto var1 = std::make_shared<GenericVariable>(0, Eigen::Vector3d(0, 0, 0));
    auto var2 = std::make_shared<GenericVariable>(1, Eigen::Vector3d(1, 1, 1));
    auto vel_var = std::make_shared<GenericVariable>(2, Eigen::Vector3d(0, 0, 0));

    double sigma = 0.5; // weight = 2.0
    LinearVelocityFactor factor(0, var1.get(), var2.get(), vel_var.get(), 1.0, sigma);

    Eigen::VectorXd residual = factor.compute_residual();
    REQUIRE(is_approx_equal(residual, 2.0 * Eigen::Vector3d(1, 1, 1), precision_tol));
}

TEST_CASE("LinearVelocityFactor: Jacobian structure", "[linear_velocity]")
{
    auto var1 = std::make_shared<GenericVariable>(0, Eigen::Vector3d(1, 2, 3));
    auto var2 = std::make_shared<GenericVariable>(1, Eigen::Vector3d(2, 3, 4));
    auto vel_var = std::make_shared<GenericVariable>(2, Eigen::Vector3d(1, 1, 1));

    double dt = 2.0;
    LinearVelocityFactor factor(0, var1.get(), var2.get(), vel_var.get(), dt, 1.0);

    std::vector<Eigen::MatrixXd> jacobians;
    factor.compute_jacobians(jacobians);

    REQUIRE(jacobians.size() == 3);
    REQUIRE(is_approx_equal(jacobians[0], -Eigen::Matrix3d::Identity(), precision_tol));
    REQUIRE(is_approx_equal(jacobians[1], Eigen::Matrix3d::Identity(), precision_tol));
    REQUIRE(is_approx_equal(jacobians[2], -dt * Eigen::Matrix3d::Identity(), precision_tol));
}

TEST_CASE("LinearVelocityFactor: analytical vs numerical Jacobians", "[linear_velocity]")
{
    auto var1 = std::make_shared<GenericVariable>(0, Eigen::Vector3d(1, 2, 3));
    auto var2 = std::make_shared<GenericVariable>(1, Eigen::Vector3d(2.5, 3.5, 4.5));
    auto vel_var = std::make_shared<GenericVariable>(2, Eigen::Vector3d(1.2, 1.8, 2.1));

    auto factor = std::make_shared<LinearVelocityFactor>(0, var1.get(), var2.get(), vel_var.get(), 2.5, 0.3);

    std::vector<Eigen::MatrixXd> J_analytic, J_numeric;
    factor->compute_jacobians(J_analytic);
    ComputeNumericalJacobians(*factor, J_numeric);

    for (size_t i = 0; i < J_analytic.size(); ++i) {
        REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-6));
    }
}

TEST_CASE("LinearVelocityFactor: initial_index constrains subset of state", "[linear_velocity]")
{
    // 6DOF variables (e.g., pose = position + rotation)
    Eigen::Matrix<double, 6, 1> var1_val, var2_val;
    var1_val << 0, 0, 0, 0.1, 0.2, 0.3;
    var2_val << 2, 4, 6, 0.1, 0.2, 0.3;

    auto var1 = std::make_shared<GenericVariable>(0, var1_val);
    auto var2 = std::make_shared<GenericVariable>(1, var2_val);
    auto vel_var = std::make_shared<GenericVariable>(2, Eigen::Vector3d(1, 2, 3));

    double dt = 2.0;
    int initial_index = 0;

    auto factor =
        std::make_shared<LinearVelocityFactor>(0, var1.get(), var2.get(), vel_var.get(), dt, 1.0, initial_index);

    Eigen::VectorXd residual = factor->compute_residual();
    REQUIRE(residual.size() == 3);
    REQUIRE(is_approx_equal(residual, Eigen::Vector3d::Zero(), precision_tol));

    std::vector<Eigen::MatrixXd> J_analytic, J_numeric;
    factor->compute_jacobians(J_analytic);
    ComputeNumericalJacobians(*factor, J_numeric);

    for (size_t i = 0; i < J_analytic.size(); ++i) {
        REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-6));
    }
}

TEST_CASE("PlaneFactor: dimensions and residual", "[plane][factor]")
{
    // Create a plane with normal (0, 0, 1) at distance 5 (z = 5 plane)
    Eigen::Vector3d normal(0.0, 0.0, 1.0);
    auto plane = std::make_shared<PlaneVariable>(1, normal, -5.0);

    // Create a point at (1, 2, 7) - should be 2 units above the plane
    Eigen::Vector3d point_pos(1.0, 2.0, 7.0);
    auto point = std::make_shared<PositionVariable>(0, point_pos);

    double sigma = 0.5;
    PlaneFactor factor(0, point.get(), plane.get(), sigma);

    SECTION("Residual dimension is correct")
    {
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.size() == 1);
    }

    SECTION("Jacobian dimensions are correct")
    {
        std::vector<Eigen::MatrixXd> jacobians;
        factor.compute_jacobians(jacobians);
        REQUIRE(jacobians.size() == 2);
        REQUIRE(jacobians[0].rows() == 1); // residual size
        REQUIRE(jacobians[0].cols() == 3); // point variable size
        REQUIRE(jacobians[1].rows() == 1); // residual size
        REQUIRE(jacobians[1].cols() == 4); // plane variable size
    }

    SECTION("Residual value is correct")
    {
        // Expected: weight * (n^T * p + d) = (1/0.5) * (1*7 + (-5)) = 2 * 2 = 4
        double expected_residual = (1.0 / sigma) * 2.0;
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(std::abs(residual(0) - expected_residual) < precision_tol);
    }

    SECTION("Point on plane has zero residual")
    {
        // Point at (3, 4, 5) should be on the z = 5 plane
        auto point_on_plane = std::make_shared<PositionVariable>(2, Eigen::Vector3d(3.0, 4.0, 5.0));
        PlaneFactor factor_zero(1, point_on_plane.get(), plane.get(), sigma);

        Eigen::VectorXd residual = factor_zero.compute_residual();
        REQUIRE(std::abs(residual(0)) < precision_tol);
    }
}


TEST_CASE("PlaneFactor: analytical Jacobian matches numerical", "[plane][factor][jacobian]")
{
    SECTION("Simple configuration with unit sigma")
    {
        // XY plane at origin
        Eigen::Vector3d normal(0.0, 0.0, 1.0);
        auto plane = std::make_shared<PlaneVariable>(1, normal, 0.0);

        // Point above the plane
        auto point = std::make_shared<PositionVariable>(0, Eigen::Vector3d(1.0, 2.0, 3.0));

        double sigma = 1.0;
        auto factor = std::make_shared<PlaneFactor>(0, point.get(), plane.get(), sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE(J_analytic[i]);
            CAPTURE(J_numeric[i]);
            REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-6));
        }
    }

    SECTION("Arbitrary plane and point with non-unit sigma")
    {
        // Plane with normal (1, 1, 1) normalized
        Eigen::Vector3d normal(1.0, 1.0, 1.0);
        auto plane = std::make_shared<PlaneVariable>(1, normal, -2.5);

        // Arbitrary point
        auto point = std::make_shared<PositionVariable>(0, Eigen::Vector3d(2.0, -1.0, 3.5));

        double sigma = 0.2;
        auto factor = std::make_shared<PlaneFactor>(0, point.get(), plane.get(), sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-6));
        }
    }

    SECTION("Works with GenericVariable as well")
    {
        Eigen::Vector3d normal(0.0, 1.0, 0.0);
        auto plane = std::make_shared<PlaneVariable>(1, normal, 3.0);

        // Use GenericVariable instead of PositionVariable
        auto point = std::make_shared<GenericVariable>(0, Eigen::Vector3d(5.0, -2.0, 1.0));

        double sigma = 0.5;
        auto factor = std::make_shared<PlaneFactor>(0, point.get(), plane.get(), sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-6));
        }
    }
}


TEST_CASE("PlaneFactor with distance scaling: analytical Jacobian matches numerical",
          "[plane][factor][jacobian][distance_scaling]")
{
    SECTION("Distance scaling with simple configuration")
    {
        // XY plane at origin
        Eigen::Vector3d normal(0.0, 0.0, 1.0);
        auto plane = std::make_shared<PlaneVariable>(1, normal, 0.0);

        // Point above the plane at (1, 2, 3)
        auto point = std::make_shared<PositionVariable>(0, Eigen::Vector3d(1.0, 2.0, 3.0));

        double sigma = 1.0;
        bool do_distance_scaling = true;
        double dist_scaling_r0 = 5.0;                   // scaling distance
        Eigen::Vector3d dist_scaling_p0(0.0, 0.0, 0.0); // scaling origin

        auto factor = std::make_shared<PlaneFactor>(0, point.get(), plane.get(), sigma, do_distance_scaling,
                                                    dist_scaling_r0, dist_scaling_p0);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE(J_analytic[i]);
            CAPTURE(J_numeric[i]);
            REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-6));
        }
    }

    SECTION("Distance scaling with arbitrary plane and point offset from origin")
    {
        // Plane with normal (1, 1, 1) normalized
        Eigen::Vector3d normal(1.0, 1.0, 1.0);
        auto plane = std::make_shared<PlaneVariable>(1, normal, -2.5);

        // Point far from scaling origin
        auto point = std::make_shared<PositionVariable>(0, Eigen::Vector3d(5.0, 3.0, 8.0));

        double sigma = 0.2;
        bool do_distance_scaling = true;
        double dist_scaling_r0 = 10.0;
        Eigen::Vector3d dist_scaling_p0(2.0, 1.0, 3.0); // non-zero scaling origin

        auto factor = std::make_shared<PlaneFactor>(0, point.get(), plane.get(), sigma, do_distance_scaling,
                                                    dist_scaling_r0, dist_scaling_p0);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-6));
        }
    }

    SECTION("Distance scaling effect on residual magnitude")
    {
        Eigen::Vector3d normal(0.0, 0.0, 1.0);
        auto plane = std::make_shared<PlaneVariable>(1, normal, 0.0);

        // Point at distance 10 from scaling origin
        auto point = std::make_shared<PositionVariable>(0, Eigen::Vector3d(0.0, 0.0, 10.0));

        double sigma = 1.0;
        double dist_scaling_r0 = 5.0;
        Eigen::Vector3d dist_scaling_p0(0.0, 0.0, 0.0);

        // Test with distance scaling
        auto factor_scaled =
            std::make_shared<PlaneFactor>(0, point.get(), plane.get(), sigma, true, dist_scaling_r0, dist_scaling_p0);

        // Test without distance scaling
        auto factor_unscaled = std::make_shared<PlaneFactor>(1, point.get(), plane.get(), sigma);

        Eigen::VectorXd res_scaled = factor_scaled->compute_residual();
        Eigen::VectorXd res_unscaled = factor_unscaled->compute_residual();

        // Scaled residual should be smaller due to distance scaling
        // scale = 1 + r/r0 = 1 + 10/5 = 3, so scaled residual should be ~1/3 of unscaled
        REQUIRE(std::abs(res_scaled(0)) < std::abs(res_unscaled(0)));
        REQUIRE(std::abs(res_scaled(0) * 3.0 - res_unscaled(0)) < precision_tol);
    }

    SECTION("Distance scaling uses the same sign convention as the unscaled residual")
    {
        // Plane z = 5 in Hessian form: n = (0, 0, 1), d = -5
        Eigen::Vector3d normal(0.0, 0.0, 1.0);
        auto plane = std::make_shared<PlaneVariable>(1, normal, -5.0);

        // Point 3 above the plane, 3 from the scaling origin at (0, 0, 5)
        auto point = std::make_shared<PositionVariable>(0, Eigen::Vector3d(0.0, 0.0, 8.0));

        double sigma = 1.0;
        double dist_scaling_r0 = 4.0;
        Eigen::Vector3d dist_scaling_p0(0.0, 0.0, 5.0);
        auto scaled = std::make_shared<PlaneFactor>(0, point.get(), plane.get(), sigma, true, dist_scaling_r0,
                                                    dist_scaling_p0);
        auto unscaled = std::make_shared<PlaneFactor>(1, point.get(), plane.get(), sigma);

        // Residual: (n^T * p + d) / scale = 3 / 1.75
        REQUIRE(std::abs(unscaled->compute_residual()(0) - 3.0) < precision_tol);
        REQUIRE(std::abs(scaled->compute_residual()(0) - 3.0 / 1.75) < precision_tol);

        // dr/dd keeps the same sign as the unscaled factor
        std::vector<Eigen::MatrixXd> jacobians;
        scaled->compute_jacobians(jacobians);
        REQUIRE(std::abs(jacobians[1](0, 3) - 1.0 / 1.75) < precision_tol);
    }
}


TEST_CASE("PlanePriorFactor: dimensions and residual", "[plane][prior][factor]")
{
    // Create plane slightly different from prior
    Eigen::Vector3d normal(0.1, 0.05, 1.0);
    auto plane = std::make_shared<PlaneVariable>(1, normal, -4.8);

    // Prior values
    Eigen::Vector3d prior_normal(0.0, 0.0, 1.0);
    double prior_distance = -5.0;
    double normal_sigma = 0.1;
    double distance_sigma = 0.5;

    PlanePriorFactor factor(0, plane.get(), prior_normal, prior_distance, normal_sigma, distance_sigma);

    SECTION("Residual dimension is correct")
    {
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.size() == 4);
    }

    SECTION("Jacobian dimensions are correct")
    {
        std::vector<Eigen::MatrixXd> jacobians;
        factor.compute_jacobians(jacobians);
        REQUIRE(jacobians.size() == 1);
        REQUIRE(jacobians[0].rows() == 4); // residual size
        REQUIRE(jacobians[0].cols() == 4); // plane variable size
    }

    SECTION("Zero residual when plane matches prior")
    {
        auto plane_at_prior = std::make_shared<PlaneVariable>(2, prior_normal, prior_distance);
        PlanePriorFactor factor_zero(1, plane_at_prior.get(), prior_normal, prior_distance, normal_sigma,
                                     distance_sigma);

        Eigen::VectorXd residual = factor_zero.compute_residual();
        REQUIRE(residual.norm() < precision_tol);
    }

    SECTION("Distance residual computed correctly")
    {
        // Plane with correct normal but wrong distance
        auto plane_dist_only = std::make_shared<PlaneVariable>(3, prior_normal, -4.0);
        PlanePriorFactor factor_dist(2, plane_dist_only.get(), prior_normal, prior_distance, normal_sigma,
                                     distance_sigma);

        Eigen::VectorXd residual = factor_dist.compute_residual();

        // Normal residual should be near zero
        REQUIRE(residual.head<3>().norm() < precision_tol);

        // Distance residual should be (1/0.5) * (-4.0 - (-5.0)) = 2.0
        REQUIRE(std::abs(residual(3) - 2.0) < precision_tol);
    }

    SECTION("Antipodal normal has non-zero residual")
    {
        auto plane_flipped = std::make_shared<PlaneVariable>(4, -prior_normal, prior_distance);
        PlanePriorFactor factor_flipped(3, plane_flipped.get(), prior_normal, prior_distance, normal_sigma,
                                        distance_sigma);

        Eigen::VectorXd residual = factor_flipped.compute_residual();
        REQUIRE(std::abs(residual.head<3>().norm() - (2.0 / normal_sigma)) < precision_tol);
    }
}


TEST_CASE("PlanePriorFactor: analytical Jacobian matches numerical", "[plane][prior][factor][jacobian]")
{
    SECTION("Simple configuration")
    {
        Eigen::Vector3d normal(0.0, 0.0, 1.0);
        auto plane = std::make_shared<PlaneVariable>(1, normal, 0.0);

        Eigen::Vector3d prior_normal(0.1, 0.0, 1.0);
        double prior_distance = -1.0;

        auto factor = std::make_shared<PlanePriorFactor>(0, plane.get(), prior_normal, prior_distance, 0.1, 0.5);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());
        REQUIRE(is_approx_equal(J_analytic[0], J_numeric[0], 1e-6));
    }

    SECTION("Arbitrary plane with different sigmas")
    {
        Eigen::Vector3d normal(1.0, 1.0, 1.0);
        auto plane = std::make_shared<PlaneVariable>(1, normal, -2.5);

        Eigen::Vector3d prior_normal(0.0, 0.0, 1.0);
        double prior_distance = -3.0;
        double normal_sigma = 0.05;
        double distance_sigma = 1.0;

        auto factor = std::make_shared<PlanePriorFactor>(0, plane.get(), prior_normal, prior_distance, normal_sigma,
                                                         distance_sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        CAPTURE(J_analytic[0]);
        CAPTURE(J_numeric[0]);
        REQUIRE(is_approx_equal(J_analytic[0], J_numeric[0], 1e-6));
    }
}


TEST_CASE("BearingObservationFactor2D: analytical Jacobian matches numerical", "[jacobian][bearing][2d]")
{
    SECTION("Simple configuration: pose at origin, landmark at (3, 0)")
    {
        // Pose at origin with zero rotation
        Eigen::Vector3d pose_state(0.0, 0.0, 0.0);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Landmark directly ahead on x-axis
        Eigen::Vector2d landmark_pos(3.0, 0.0);
        auto landmark = std::make_shared<GenericVariable>(1, landmark_pos);

        // Bearing angle should be 0 (pointing along x-axis in pose frame)
        double bearing_angle_obs = 0.0;
        double sigma = 0.1;

        auto factor =
            std::make_shared<BearingObservationFactor2D>(0, pose.get(), landmark.get(), bearing_angle_obs, sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE(J_analytic[i]);
            CAPTURE(J_numeric[i]);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Rotated pose: 45 degrees")
    {
        // Pose at (1, 2) with 45 degree rotation
        Eigen::Vector3d pose_state(1.0, 2.0, PI / 4);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Landmark offset from pose
        Eigen::Vector2d landmark_pos(4.0, 5.0);
        auto landmark = std::make_shared<GenericVariable>(1, landmark_pos);

        // Compute expected bearing angle
        Eigen::Vector2d delta_world = landmark_pos - pose_state.head<2>();
        Eigen::Matrix2d R_T = pose->dcm_2d().transpose();
        Eigen::Vector2d delta_local = R_T * delta_world;
        double bearing_angle_obs = std::atan2(delta_local(1), delta_local(0));

        double sigma = 0.05;

        auto factor =
            std::make_shared<BearingObservationFactor2D>(0, pose.get(), landmark.get(), bearing_angle_obs, sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE(J_analytic[i]);
            CAPTURE(J_numeric[i]);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Negative rotation and offset landmark")
    {
        // Pose at (-2, 3) with -60 degree rotation
        Eigen::Vector3d pose_state(-2.0, 3.0, -PI / 3);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Landmark behind and to the side
        Eigen::Vector2d landmark_pos(-5.0, 1.0);
        auto landmark = std::make_shared<GenericVariable>(1, landmark_pos);

        // Compute expected bearing angle
        Eigen::Vector2d delta_world = landmark_pos - pose_state.head<2>();
        Eigen::Matrix2d R_T = pose->dcm_2d().transpose();
        Eigen::Vector2d delta_local = R_T * delta_world;
        double bearing_angle_obs = std::atan2(delta_local(1), delta_local(0));

        double sigma = 0.2;

        auto factor =
            std::make_shared<BearingObservationFactor2D>(0, pose.get(), landmark.get(), bearing_angle_obs, sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE(J_analytic[i]);
            CAPTURE(J_numeric[i]);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Test residual wrapping across ±π boundary")
    {
        // Pose at origin with zero rotation
        Eigen::Vector3d pose_state(0.0, 0.0, 0.0);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Landmark behind (negative x direction)
        Eigen::Vector2d landmark_pos(-3.0, 0.1);
        auto landmark = std::make_shared<GenericVariable>(1, landmark_pos);

        // Observed bearing near +π
        double bearing_angle_obs = PI - 0.05;
        double sigma = 0.1;

        auto factor =
            std::make_shared<BearingObservationFactor2D>(0, pose.get(), landmark.get(), bearing_angle_obs, sigma);

        // Compute residual - should be small and wrapped properly
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.size() == 1);

        // The actual bearing is approximately π (pointing backwards)
        // So residual should be small, not ~2π
        REQUIRE(std::abs(residual(0)) < 1.0);

        // Test Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }
}


TEST_CASE("Pose2DPriorFactor: analytical Jacobian matches numerical", "[jacobian][prior][2d]")
{
    SECTION("Simple configuration: prior at origin")
    {
        // Pose slightly offset from origin
        Eigen::Vector3d pose_state(0.1, 0.2, 0.05);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Prior at origin
        Eigen::Vector3d pose_prior(0.0, 0.0, 0.0);
        double position_sigma = 0.5;
        double angle_sigma = 0.1;

        auto factor = std::make_shared<Pose2DPriorFactor>(0, pose.get(), pose_prior, position_sigma, angle_sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE(J_analytic[i]);
            CAPTURE(J_numeric[i]);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Arbitrary pose and prior")
    {
        // Pose at some arbitrary location
        Eigen::Vector3d pose_state(2.5, -1.3, PI / 3);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Prior offset from pose
        Eigen::Vector3d pose_prior(2.0, -1.0, PI / 4);
        double position_sigma = 0.2;
        double angle_sigma = 0.05;

        auto factor = std::make_shared<Pose2DPriorFactor>(0, pose.get(), pose_prior, position_sigma, angle_sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Critical test: angle wrapping at +π boundary")
    {
        // Current pose at angle near -π
        Eigen::Vector3d pose_state(0.0, 0.0, -PI + 0.05);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Prior at angle near +π (should be nearly the same angle!)
        Eigen::Vector3d pose_prior(0.0, 0.0, PI - 0.05);
        double position_sigma = 1.0;
        double angle_sigma = 0.1;

        auto factor = std::make_shared<Pose2DPriorFactor>(0, pose.get(), pose_prior, position_sigma, angle_sigma);

        // Compute residual
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.size() == 3);

        // Position residuals should be zero
        REQUIRE(std::abs(residual(0)) < precision_tol);
        REQUIRE(std::abs(residual(1)) < precision_tol);

        // Angle residual should be small (NOT ~2π!)
        // The actual angular difference is -π+0.05 - (π-0.05) = -2π+0.1
        // After wrapping, this should be approximately 0.1 radians
        double angle_weight = 1.0 / angle_sigma;
        double expected_angle_error = 0.1; // Wrapped difference
        REQUIRE(std::abs(residual(2) - angle_weight * expected_angle_error) < 0.01);

        // Test Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Critical test: angle wrapping at -π boundary")
    {
        // Current pose at angle near +π
        Eigen::Vector3d pose_state(1.0, 2.0, PI - 0.03);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Prior at angle near -π (should be nearly the same angle!)
        Eigen::Vector3d pose_prior(1.0, 2.0, -PI + 0.03);
        double position_sigma = 0.5;
        double angle_sigma = 0.2;

        auto factor = std::make_shared<Pose2DPriorFactor>(0, pose.get(), pose_prior, position_sigma, angle_sigma);

        // Compute residual
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.size() == 3);

        // Position residuals should be zero
        REQUIRE(std::abs(residual(0)) < precision_tol);
        REQUIRE(std::abs(residual(1)) < precision_tol);

        // Angle residual should be small (NOT ~2π!)
        // The actual angular difference is π-0.03 - (-π+0.03) = 2π-0.06
        // After wrapping, this should be approximately -0.06 radians
        double angle_weight = 1.0 / angle_sigma;
        double expected_angle_error = -0.06; // Wrapped difference
        REQUIRE(std::abs(residual(2) - angle_weight * expected_angle_error) < 0.01);

        // Test Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Test: exact match at π (both sides)")
    {
        // Current pose at exactly +π
        Eigen::Vector3d pose_state(0.0, 0.0, PI);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Prior at exactly -π (same angle as +π!)
        Eigen::Vector3d pose_prior(0.0, 0.0, -PI);
        double position_sigma = 1.0;
        double angle_sigma = 0.1;

        auto factor = std::make_shared<Pose2DPriorFactor>(0, pose.get(), pose_prior, position_sigma, angle_sigma);

        // Compute residual
        Eigen::VectorXd residual = factor->compute_residual();

        // All residuals should be essentially zero
        REQUIRE(std::abs(residual(0)) < precision_tol);
        REQUIRE(std::abs(residual(1)) < precision_tol);
        REQUIRE(std::abs(residual(2)) < 1e-6); // Angle difference should be ~0, not 2π

        // Test Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }
}

TEST_CASE("Pose2DBetweenFactor: analytical Jacobian matches numerical", "[jacobian][between][2d]")
{
    SECTION("Simple configuration: both poses at origin")
    {
        // First pose at origin
        Eigen::Vector3d pose_a_state(0.0, 0.0, 0.0);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);

        // Second pose slightly offset
        Eigen::Vector3d pose_b_state(1.0, 0.5, 0.1);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // Measured between (expected relative pose)
        Eigen::Vector3d measured_between(1.0, 0.5, 0.1);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);

        double position_sigma = 0.1;
        double angle_sigma = 0.05;

        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE(J_analytic[i]);
            CAPTURE(J_numeric[i]);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Arbitrary poses with non-zero rotation")
    {
        // First pose at arbitrary location
        Eigen::Vector3d pose_a_state(2.0, -1.0, PI / 4);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);

        // Second pose at different location
        Eigen::Vector3d pose_b_state(3.5, 0.5, PI / 3);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // Measured between (different from actual to create non-zero residual)
        Eigen::Vector3d measured_between(1.0, 1.0, 0.0);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);

        double position_sigma = 0.2;
        double angle_sigma = 0.1;

        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Critical test: angle wrapping at +π boundary")
    {
        // First pose at angle near -π
        Eigen::Vector3d pose_a_state(0.0, 0.0, -PI + 0.05);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);

        // Second pose at angle near +π
        Eigen::Vector3d pose_b_state(0.0, 0.0, PI - 0.05);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // Measured between: the relative angle should be small (wrapped)
        Eigen::Vector3d measured_between(0.0, 0.0, 0.0);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);

        double position_sigma = 1.0;
        double angle_sigma = 0.1;

        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma);

        // Compute residual
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.size() == 3);

        // Position residuals should be zero
        REQUIRE(std::abs(residual(0)) < precision_tol);
        REQUIRE(std::abs(residual(1)) < precision_tol);

        // Angle residual should be small (NOT ~2π!)
        // The actual relative angle is (π-0.05) - (-π+0.05) = 2π-0.1
        // After wrapping, this should be approximately -0.1 radians
        double angle_weight = 1.0 / angle_sigma;
        double expected_angle_error = -0.1; // Wrapped difference
        REQUIRE(std::abs(residual(2) - angle_weight * expected_angle_error) < 0.01);

        // Test Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Critical test: angle wrapping at -π boundary")
    {
        // First pose at angle near +π
        Eigen::Vector3d pose_a_state(1.0, 2.0, PI - 0.03);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);

        // Second pose at angle near -π
        Eigen::Vector3d pose_b_state(1.0, 2.0, -PI + 0.03);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // Measured between: the relative angle should be small (wrapped)
        Eigen::Vector3d measured_between(0.0, 0.0, 0.0);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);

        double position_sigma = 0.5;
        double angle_sigma = 0.2;

        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma);

        // Compute residual
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.size() == 3);

        // Position residuals should be zero
        REQUIRE(std::abs(residual(0)) < precision_tol);
        REQUIRE(std::abs(residual(1)) < precision_tol);

        // Angle residual should be small (NOT ~2π!)
        // The actual relative angle is (-π+0.03) - (π-0.03) = -2π+0.06
        // After wrapping, this should be approximately 0.06 radians
        double angle_weight = 1.0 / angle_sigma;
        double expected_angle_error = 0.06; // Wrapped difference
        REQUIRE(std::abs(residual(2) - angle_weight * expected_angle_error) < 0.01);

        // Test Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Test with solveable measured variable")
    {
        // First pose
        Eigen::Vector3d pose_a_state(1.0, 2.0, 0.3);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);

        // Second pose
        Eigen::Vector3d pose_b_state(2.5, 3.5, 0.8);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // Measured between (not constant - can be optimized)
        Eigen::Vector3d measured_between(1.0, 1.0, 0.5);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);
        measured_var->set_constant(false); // Make it solveable

        double position_sigma = 0.1;
        double angle_sigma = 0.05;

        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma);

        // Test Jacobians with respect to all three variables
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());
        REQUIRE(J_analytic.size() == 3); // pose_a, pose_b, measured_between

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }
}


TEST_CASE("RangeBearingFactor2D: basic functionality", "[range_bearing][2d]")
{
    SECTION("Residual dimensions and near-zero error at truth")
    {
        // Pose at origin with zero rotation
        Eigen::Vector3d pose_state(0.0, 0.0, 0.0);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Landmark at known position
        Eigen::Vector2d landmark_pos(3.0, 4.0);
        auto landmark = std::make_shared<GenericVariable>(1, landmark_pos);

        // Ground truth range and bearing
        double range_obs = 5.0;                          // sqrt(3^2 + 4^2)
        double bearing_angle_obs = std::atan2(4.0, 3.0); // atan2(y, x)
        double range_sigma = 0.1;
        double bearing_sigma = 0.05;

        auto factor = std::make_shared<RangeBearingFactor2D>(0, pose.get(), landmark.get(), range_obs,
                                                             bearing_angle_obs, range_sigma, bearing_sigma);

        // Check residual size
        REQUIRE(factor->residual_size() == 2);

        // Compute residual - should be near zero since we're at ground truth
        Eigen::VectorXd res = factor->compute_residual();
        REQUIRE(res.size() == 2);
        REQUIRE(std::abs(res(0)) < 1e-9); // range error
        REQUIRE(std::abs(res(1)) < 1e-9); // bearing error

        // Check weights
        const auto& diag_w = std::get<Eigen::VectorXd>(factor->noise_weight());
        REQUIRE(std::abs(diag_w(0) - 1.0 / range_sigma) < 1e-9);
        REQUIRE(std::abs(diag_w(1) - 1.0 / bearing_sigma) < 1e-9);
    }

    SECTION("Jacobian dimensions")
    {
        // Simple configuration
        Eigen::Vector3d pose_state(1.0, 1.0, 0.0);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        Eigen::Vector2d landmark_pos(4.0, 5.0);
        auto landmark = std::make_shared<GenericVariable>(1, landmark_pos);

        double range_obs = 5.0;
        double bearing_angle_obs = 0.0;

        auto factor =
            std::make_shared<RangeBearingFactor2D>(0, pose.get(), landmark.get(), range_obs, bearing_angle_obs);

        std::vector<Eigen::MatrixXd> jacobians;
        factor->compute_jacobians(jacobians);

        REQUIRE(jacobians.size() == 2);
        REQUIRE(jacobians[0].rows() == 2); // 2D residual
        REQUIRE(jacobians[0].cols() == 3); // w.r.t. [x, y, theta]
        REQUIRE(jacobians[1].rows() == 2); // 2D residual
        REQUIRE(jacobians[1].cols() == 2); // w.r.t. [lx, ly]
    }
}


TEST_CASE("RangeBearingFactor2D: analytical Jacobian matches numerical", "[jacobian][range_bearing][2d]")
{
    SECTION("Pose at origin, landmark at (3, 4)")
    {
        // Pose at origin with zero rotation
        Eigen::Vector3d pose_state(0.0, 0.0, 0.0);
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Landmark position
        Eigen::Vector2d landmark_pos(3.0, 4.0);
        auto landmark = std::make_shared<GenericVariable>(1, landmark_pos);

        // Range and bearing
        double range_obs = 5.0;
        double bearing_angle_obs = std::atan2(4.0, 3.0);
        double range_sigma = 0.2;
        double bearing_sigma = 0.1;

        auto factor = std::make_shared<RangeBearingFactor2D>(0, pose.get(), landmark.get(), range_obs,
                                                             bearing_angle_obs, range_sigma, bearing_sigma);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE(J_analytic[i]);
            CAPTURE(J_numeric[i]);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Rotated pose at 30 degrees")
    {
        // Pose with rotation
        Eigen::Vector3d pose_state(1.0, 2.0, PI / 6); // 30 degrees
        auto pose = std::make_shared<Pose2DVariable>(0, pose_state);

        // Landmark offset from pose
        Eigen::Vector2d landmark_pos(5.0, 6.0);
        auto landmark = std::make_shared<GenericVariable>(1, landmark_pos);

        // Compute expected measurements
        Eigen::Vector2d delta_world = landmark_pos - pose_state.head<2>();
        double c = std::cos(PI / 6);
        double s = std::sin(PI / 6);
        Eigen::Matrix2d R_T;
        R_T << c, s, -s, c;
        Eigen::Vector2d delta_local = R_T * delta_world;

        double range_obs = delta_local.norm();
        double bearing_angle_obs = std::atan2(delta_local(1), delta_local(0));

        auto factor =
            std::make_shared<RangeBearingFactor2D>(0, pose.get(), landmark.get(), range_obs, bearing_angle_obs);

        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }
}

TEST_CASE("PosePositionBetweenFactor with local_frame=true: analytical Jacobian matches numerical",
          "[jacobian][between][3d][local_frame]")
{
    SECTION("Simple configuration: pose A at origin, pose B offset")
    {
        // Pose A at origin with identity rotation
        auto pose_a = std::make_shared<PoseVariable>(0, Eigen::Vector3d(0, 0, 0), Eigen::Matrix3d::Identity());

        // Pose B offset from pose A
        auto pose_b = std::make_shared<PoseVariable>(1, Eigen::Vector3d(1, 2, 3), Eigen::Matrix3d::Identity());

        // Measured relative offset in pose_a's local frame (which is currently world frame)
        Eigen::Vector3d measured_vec(1, 2, 3);
        auto measured = std::make_shared<GenericVariable>(2, measured_vec);

        double sigma = 1.0;
        auto factor = std::make_shared<PosePositionBetweenFactor>(0, pose_a.get(), pose_b.get(), measured.get(), sigma,
                                                                  true); // local_frame=true

        // Residual should be zero when measurement matches
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(is_approx_equal(residual, Eigen::Vector3d::Zero(), precision_tol));

        // Verify Jacobians against numerical differentiation
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            if ((J_analytic[i] - J_numeric[i]).norm() >= 1e-6) {
                INFO("J_analytic[" << i << "]:\n" << J_analytic[i]);
                INFO("J_numeric[" << i << "]:\n" << J_numeric[i]);
                INFO("Difference:\n" << (J_analytic[i] - J_numeric[i]));
            }
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Pose A rotated: local frame matters")
    {
        // Pose A at origin but rotated 90 degrees about Z
        Eigen::Matrix3d R_a = Eigen::AngleAxisd(PI / 2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        auto pose_a = std::make_shared<PoseVariable>(0, Eigen::Vector3d(0, 0, 0), R_a);

        // Pose B at (1,0,0) in world frame
        auto pose_b = std::make_shared<PoseVariable>(1, Eigen::Vector3d(1, 0, 0), Eigen::Matrix3d::Identity());

        // In pose_a's frame (rotated 90deg about Z), the offset is computed as:
        // diff_A = R_a * diff_W = R_a * [1, 0, 0]
        Eigen::Vector3d measured_vec = R_a * Eigen::Vector3d(1, 0, 0);
        auto measured = std::make_shared<GenericVariable>(2, measured_vec);

        double sigma = 1.0;
        auto factor = std::make_shared<PosePositionBetweenFactor>(0, pose_a.get(), pose_b.get(), measured.get(), sigma,
                                                                  true); // local_frame=true

        // Residual should be zero when measurement matches
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(is_approx_equal(residual, Eigen::Vector3d::Zero(), 1e-8));

        // Verify Jacobians against numerical differentiation
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            INFO("J_analytic[" << i << "]:\n" << J_analytic[i]);
            INFO("J_numeric[" << i << "]:\n" << J_numeric[i]);
            INFO("Difference:\n" << (J_analytic[i] - J_numeric[i]));
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Negative rotation: arbitrary rotation with negative components")
    {
        // Pose A with rotation that has negative components
        Eigen::Vector3d rotvec_a(-0.3, 0.2, -0.4);
        Eigen::Matrix3d R_a = ExpMapSO3(rotvec_a);
        Eigen::Vector3d pos_a(1.5, -0.5, 2.0);
        auto pose_a = std::make_shared<PoseVariable>(0, pos_a, R_a);

        // Pose B with different rotation and position
        Eigen::Vector3d rotvec_b(0.1, -0.25, 0.15);
        Eigen::Matrix3d R_b = ExpMapSO3(rotvec_b);
        Eigen::Vector3d pos_b(3.0, 1.5, 4.5);
        auto pose_b = std::make_shared<PoseVariable>(1, pos_b, R_b);

        // Compute expected measurement in pose_a's local frame
        Eigen::Vector3d diff_W = pos_b - pos_a;
        Eigen::Vector3d diff_A = R_a * diff_W;
        auto measured = std::make_shared<GenericVariable>(2, diff_A);

        double sigma = 0.3;
        auto factor =
            std::make_shared<PosePositionBetweenFactor>(0, pose_a.get(), pose_b.get(), measured.get(), sigma, true);

        // Residual should be close to zero
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.norm() < 1e-8);

        // Verify Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            if ((J_analytic[i] - J_numeric[i]).norm() >= 1e-6) {
                std::cout << "\n=== JACOBIAN MISMATCH ===" << std::endl;
                std::cout << "J_analytic[" << i << "]:\n" << J_analytic[i] << std::endl;
                std::cout << "J_numeric[" << i << "]:\n" << J_numeric[i] << std::endl;
                std::cout << "Difference:\n" << (J_analytic[i] - J_numeric[i]) << std::endl;
                std::cout << "========================\n" << std::endl;
            }
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("General configuration: both poses rotated and translated")
    {
        // Pose A with arbitrary rotation and position
        Eigen::Vector3d rotvec_a(0.1, 0.2, 0.3);
        Eigen::Matrix3d R_a = ExpMapSO3(rotvec_a);
        Eigen::Vector3d pos_a(1, 2, 3);
        auto pose_a = std::make_shared<PoseVariable>(0, pos_a, R_a);

        // Pose B with different rotation and position
        Eigen::Vector3d rotvec_b(-0.15, 0.25, -0.1);
        Eigen::Matrix3d R_b = ExpMapSO3(rotvec_b);
        Eigen::Vector3d pos_b(4, 5, 6);
        auto pose_b = std::make_shared<PoseVariable>(1, pos_b, R_b);

        // Compute true relative offset in pose_a's frame
        Eigen::Vector3d diff_W = pos_b - pos_a;
        Eigen::Vector3d diff_A = R_a * diff_W; // Transform to pose_a's frame: diff_A = dcm_AW * diff_W
        auto measured = std::make_shared<GenericVariable>(2, diff_A);

        double sigma = 0.5;
        auto factor = std::make_shared<PosePositionBetweenFactor>(0, pose_a.get(), pose_b.get(), measured.get(), sigma,
                                                                  true); // local_frame=true

        // Residual should be close to zero
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.norm() < 1e-8);

        // Verify Jacobians against numerical differentiation
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            INFO("J_analytic[" << i << "]:\n" << J_analytic[i]);
            INFO("J_numeric[" << i << "]:\n" << J_numeric[i]);
            INFO("Difference:\n" << (J_analytic[i] - J_numeric[i]));
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Constant pose_a: verify Jacobian handling")
    {
        // Pose A is constant (e.g., fixed origin)
        Eigen::Vector3d rotvec_a(0.2, -0.1, 0.3);
        Eigen::Matrix3d R_a = ExpMapSO3(rotvec_a);
        auto pose_a = std::make_shared<PoseVariable>(0, Eigen::Vector3d(0, 0, 0), R_a);
        pose_a->set_constant(true);

        // Pose B is variable
        auto pose_b = std::make_shared<PoseVariable>(1, Eigen::Vector3d(2, 1, 3), Eigen::Matrix3d::Identity());

        // Compute measurement in pose_a's frame
        Eigen::Vector3d diff_W = pose_b->pos_W() - pose_a->pos_W();
        Eigen::Vector3d diff_A = R_a * diff_W;
        auto measured = std::make_shared<GenericVariable>(2, diff_A);

        double sigma = 1.0;
        auto factor =
            std::make_shared<PosePositionBetweenFactor>(0, pose_a.get(), pose_b.get(), measured.get(), sigma, true);

        // Verify Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == 3);
        REQUIRE(J_analytic[0].size() == 0); // pose_a is constant, should be empty
        REQUIRE(J_analytic[1].rows() == 3); // pose_b should have Jacobian
        REQUIRE(J_analytic[1].cols() == 6);

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            if (J_analytic[i].size() > 0) {
                CAPTURE(i);
                CAPTURE((J_analytic[i] - J_numeric[i]).norm());
                if ((J_analytic[i] - J_numeric[i]).norm() >= 1e-6) {
                    std::cout << "\n=== JACOBIAN MISMATCH ===" << std::endl;
                    std::cout << "J_analytic[" << i << "]:\n" << J_analytic[i] << std::endl;
                    std::cout << "J_numeric[" << i << "]:\n" << J_numeric[i] << std::endl;
                    std::cout << "Difference:\n" << (J_analytic[i] - J_numeric[i]) << std::endl;
                    std::cout << "========================\n" << std::endl;
                }
                REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
            }
        }
    }

    SECTION("Verify local_frame=false still works (backward compatibility)")
    {
        // Pose A and B in world frame
        auto pose_a = std::make_shared<PoseVariable>(0, Eigen::Vector3d(0, 0, 0), Eigen::Matrix3d::Identity());
        auto pose_b = std::make_shared<PoseVariable>(1, Eigen::Vector3d(1, 2, 3), Eigen::Matrix3d::Identity());

        // Measured in world frame
        Eigen::Vector3d measured_vec(1, 2, 3);
        auto measured = std::make_shared<GenericVariable>(2, measured_vec);

        double sigma = 1.0;
        auto factor = std::make_shared<PosePositionBetweenFactor>(0, pose_a.get(), pose_b.get(), measured.get(), sigma,
                                                                  false); // local_frame=false

        // Residual should be zero
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(is_approx_equal(residual, Eigen::Vector3d::Zero(), precision_tol));

        // Verify Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            INFO("J_analytic[" << i << "]:\n" << J_analytic[i]);
            INFO("J_numeric[" << i << "]:\n" << J_numeric[i]);
            INFO("Difference:\n" << (J_analytic[i] - J_numeric[i]));
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }
}

TEST_CASE("Pose2DBetweenFactor with local_frame=true: analytical Jacobian matches numerical",
          "[jacobian][between][2d][local_frame]")
{
    SECTION("Simple configuration: pose A at origin, pose B offset")
    {
        // Pose A at origin with zero rotation
        Eigen::Vector3d pose_a_state(0.0, 0.0, 0.0);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);

        // Pose B offset from pose A
        Eigen::Vector3d pose_b_state(1.0, 2.0, 0.0);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // Measured relative offset in pose_a's local frame [dx, dy, dtheta]
        Eigen::Vector3d measured_between(1.0, 2.0, 0.0);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);

        double position_sigma = 1.0;
        double angle_sigma = 0.1;
        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma, true); // local_frame=true

        // Residual should be zero when measurement matches
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(is_approx_equal(residual, Eigen::Vector3d::Zero(), precision_tol));

        // Verify Jacobians against numerical differentiation
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            INFO("J_analytic[" << i << "]:\n" << J_analytic[i]);
            INFO("J_numeric[" << i << "]:\n" << J_numeric[i]);
            INFO("Difference:\n" << (J_analytic[i] - J_numeric[i]));
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Pose A rotated: local frame matters")
    {
        // Pose A at origin but rotated 90 degrees
        Eigen::Vector3d pose_a_state(0.0, 0.0, PI / 2);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);

        // Pose B at (1, 0) in world frame
        Eigen::Vector3d pose_b_state(1.0, 0.0, PI / 2);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // In pose_a's frame (rotated 90deg), offset (1,0) in world becomes (0, -1) in local
        // R(90deg)^T * [1, 0] = [0, -1]
        Eigen::Matrix2d R_a = pose_a->dcm_2d();
        Eigen::Vector2d diff_W = pose_b->pos_2d() - pose_a->pos_2d();
        Eigen::Vector2d diff_A = R_a.transpose() * diff_W;
        REQUIRE(is_approx_equal(diff_A, Eigen::Vector2d(0.0, -1.0), precision_tol));
        Eigen::Vector3d measured_between(diff_A(0), diff_A(1), 0.0);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);

        double position_sigma = 1.0;
        double angle_sigma = 0.1;
        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma, true); // local_frame=true

        // Residual should be close to zero
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.norm() < 1e-8);

        // Verify Jacobians against numerical differentiation
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            INFO("J_analytic[" << i << "]:\n" << J_analytic[i]);
            INFO("J_numeric[" << i << "]:\n" << J_numeric[i]);
            INFO("Difference:\n" << (J_analytic[i] - J_numeric[i]));
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Negative rotation: pose A rotated -π/3")
    {
        // Pose A at origin but rotated -60 degrees
        Eigen::Vector3d pose_a_state(0.0, 0.0, -PI / 3);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);

        // Pose B offset in world frame
        Eigen::Vector3d pose_b_state(2.0, 1.0, -PI / 6);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // Compute expected measurement in pose_a's local frame
        Eigen::Matrix2d R_a = pose_a->dcm_2d();
        Eigen::Vector2d diff_W = pose_b->pos_2d() - pose_a->pos_2d();
        Eigen::Vector2d diff_A = R_a.transpose() * diff_W;
        double theta_diff = pose_b->theta() - pose_a->theta();
        Eigen::Vector3d measured_between(diff_A(0), diff_A(1), theta_diff);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);

        double position_sigma = 0.5;
        double angle_sigma = 0.1;
        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma, true); // local_frame=true

        // Residual should be close to zero
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.norm() < 1e-8);

        // Verify Jacobians against numerical differentiation
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            if ((J_analytic[i] - J_numeric[i]).norm() >= 1e-6) {
                std::cout << "\n=== JACOBIAN MISMATCH ===" << std::endl;
                std::cout << "J_analytic[" << i << "]:\n" << J_analytic[i] << std::endl;
                std::cout << "J_numeric[" << i << "]:\n" << J_numeric[i] << std::endl;
                std::cout << "Difference:\n" << (J_analytic[i] - J_numeric[i]) << std::endl;
                std::cout << "========================\n" << std::endl;
            }
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("General configuration: both poses rotated and translated")
    {
        // Pose A with arbitrary rotation and position
        Eigen::Vector3d pose_a_state(1.5, 2.3, 0.5);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);

        // Pose B with different rotation and position
        Eigen::Vector3d pose_b_state(3.2, 1.7, -0.3);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // Compute true relative offset in pose_a's frame
        Eigen::Matrix2d R_a = pose_a->dcm_2d();
        Eigen::Vector2d diff_W = pose_b->pos_2d() - pose_a->pos_2d();
        Eigen::Vector2d diff_A = R_a.transpose() * diff_W;
        double theta_diff = pose_b->theta() - pose_a->theta();
        Eigen::Vector3d measured_between(diff_A(0), diff_A(1), theta_diff);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);

        double position_sigma = 0.2;
        double angle_sigma = 0.05;
        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma, true); // local_frame=true

        // Residual should be close to zero
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(residual.norm() < 1e-8);

        // Verify Jacobians against numerical differentiation
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            CAPTURE((J_analytic[i] - J_numeric[i]).norm());
            INFO("J_analytic[" << i << "]:\n" << J_analytic[i]);
            INFO("J_numeric[" << i << "]:\n" << J_numeric[i]);
            INFO("Difference:\n" << (J_analytic[i] - J_numeric[i]));
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }

    SECTION("Constant pose_a: verify Jacobian handling")
    {
        // Pose A is constant with rotation
        Eigen::Vector3d pose_a_state(0.5, 0.3, PI / 4);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);
        pose_a->set_constant(true);

        // Pose B is variable
        Eigen::Vector3d pose_b_state(2.5, 1.8, PI / 6);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // Compute measurement in pose_a's frame
        Eigen::Matrix2d R_a = pose_a->dcm_2d();
        Eigen::Vector2d diff_W = pose_b->pos_2d() - pose_a->pos_2d();
        Eigen::Vector2d diff_A = R_a.transpose() * diff_W;
        double theta_diff = pose_b->theta() - pose_a->theta();
        Eigen::Vector3d measured_between(diff_A(0), diff_A(1), theta_diff);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);

        double position_sigma = 0.5;
        double angle_sigma = 0.1;
        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma, true);

        // Verify Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == 3);
        REQUIRE(J_analytic[0].size() == 0); // pose_a is constant, should be empty
        REQUIRE(J_analytic[1].rows() == 3); // pose_b should have Jacobian
        REQUIRE(J_analytic[1].cols() == 3);

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            if (J_analytic[i].size() > 0) {
                CAPTURE(i);
                CAPTURE((J_analytic[i] - J_numeric[i]).norm());
                if ((J_analytic[i] - J_numeric[i]).norm() >= 1e-6) {
                    std::cout << "\n=== JACOBIAN MISMATCH ===" << std::endl;
                    std::cout << "J_analytic[" << i << "]:\n" << J_analytic[i] << std::endl;
                    std::cout << "J_numeric[" << i << "]:\n" << J_numeric[i] << std::endl;
                    std::cout << "Difference:\n" << (J_analytic[i] - J_numeric[i]) << std::endl;
                    std::cout << "========================\n" << std::endl;
                }
                REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
            }
        }
    }

    SECTION("Verify local_frame=false still works (backward compatibility)")
    {
        // Pose A and B in world frame
        Eigen::Vector3d pose_a_state(0.0, 0.0, 0.0);
        auto pose_a = std::make_shared<Pose2DVariable>(0, pose_a_state);

        Eigen::Vector3d pose_b_state(1.0, 2.0, 0.5);
        auto pose_b = std::make_shared<Pose2DVariable>(1, pose_b_state);

        // Measured in world frame
        Eigen::Vector3d measured_between(1.0, 2.0, 0.5);
        auto measured_var = std::make_shared<GenericVariable>(2, measured_between);

        double position_sigma = 1.0;
        double angle_sigma = 0.1;
        auto factor = std::make_shared<Pose2DBetweenFactor>(0, pose_a.get(), pose_b.get(), measured_var.get(),
                                                            position_sigma, angle_sigma, false); // local_frame=false

        // Residual should be zero
        Eigen::VectorXd residual = factor->compute_residual();
        REQUIRE(is_approx_equal(residual, Eigen::Vector3d::Zero(), precision_tol));

        // Verify Jacobians
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor->compute_jacobians(J_analytic);
        ComputeNumericalJacobians(*factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());

        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            INFO("J_analytic[" << i << "]:\n" << J_analytic[i]);
            INFO("J_numeric[" << i << "]:\n" << J_numeric[i]);
            INFO("Difference:\n" << (J_analytic[i] - J_numeric[i]));
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }
}

TEST_CASE("CoordinateTransformFactor: dimensions and residual with identity transform")
{
    auto transform_AB = std::make_shared<SimilarityTransformVariable>(
        0, Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity(), 1.0);

    Eigen::Vector3d landmark_pos(1.0, 2.0, 3.0);
    auto lm_A = std::make_shared<PositionVariable>(3, landmark_pos);
    auto lm_B = std::make_shared<PositionVariable>(4, landmark_pos);

    double sigma = 1.0;
    CoordinateTransformFactor factor(0, transform_AB.get(), lm_A.get(), lm_B.get(), sigma);

    SECTION("Residual dimension is correct")
    {
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.size() == 3);
    }

    SECTION("Jacobian dimensions are correct")
    {
        std::vector<Eigen::MatrixXd> jacobians;
        factor.compute_jacobians(jacobians);
        REQUIRE(jacobians.size() == 3);
        REQUIRE(jacobians[0].rows() == 3); // w.r.t SimilarityTransformVariable (7 DOF)
        REQUIRE(jacobians[0].cols() == 7);
        REQUIRE(jacobians[1].rows() == 3); // w.r.t lm_A (3 DOF)
        REQUIRE(jacobians[1].cols() == 3);
        REQUIRE(jacobians[2].rows() == 3); // w.r.t lm_B (3 DOF)
        REQUIRE(jacobians[2].cols() == 3);
    }

    SECTION("Residual is zero for identity transform")
    {
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.norm() < 1e-9);
    }

    SECTION("Analytical Jacobian matches numerical")
    {
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;

        factor.compute_jacobians(J_analytic);
        ComputeNumericalJacobians(factor, J_numeric);

        REQUIRE(J_analytic.size() == J_numeric.size());
        for (size_t i = 0; i < J_analytic.size(); ++i) {
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }
}

TEST_CASE("CoordinateTransformFactor: non-trivial transform")
{
    Eigen::Matrix3d dcm_AB;
    dcm_AB << 0, -1, 0, 1, 0, 0, 0, 0, 1;
    Eigen::Vector3d origin(1.0, 2.0, 0.5);
    auto transform_AB = std::make_shared<SimilarityTransformVariable>(0, origin, dcm_AB, 2.0);

    Eigen::Vector3d lm_B_pos(1.0, 0.0, 0.5);
    auto lm_B = std::make_shared<PositionVariable>(4, lm_B_pos);

    Eigen::Vector3d lm_A_expected = 2.0 * dcm_AB * lm_B_pos + origin;
    auto lm_A = std::make_shared<PositionVariable>(3, lm_A_expected);

    double sigma = 0.5;
    CoordinateTransformFactor factor(0, transform_AB.get(), lm_A.get(), lm_B.get(), sigma);

    SECTION("Residual is zero when transform is satisfied")
    {
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE(residual.norm() < 1e-9);
    }

    SECTION("Residual scales with sigma")
    {
        lm_A->set_pos_W(lm_A_expected + Eigen::Vector3d(0.5, -0.25, 0.75));
        Eigen::VectorXd residual = factor.compute_residual();
        REQUIRE((residual - (1.0 / sigma) * Eigen::Vector3d(0.5, -0.25, 0.75)).norm() < 1e-9);
    }

    SECTION("Analytical Jacobian matches numerical at non-zero residual")
    {
        lm_A->set_pos_W(lm_A_expected + Eigen::Vector3d(0.3, -0.4, 0.2));
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;
        factor.compute_jacobians(J_analytic);
        ComputeNumericalJacobians(factor, J_numeric);
        REQUIRE(J_analytic.size() == J_numeric.size());
        for (size_t i = 0; i < J_analytic.size(); ++i) {
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-6);
        }
    }
}

TEST_CASE("CoordinateTransformFactor: explicit PositionOnly, RotationOnly, PositionAndRotation modes")
{
    const Eigen::Matrix3d dcm_AB = ExpMapSO3(Eigen::Vector3d(0.25, -0.4, 0.6));
    auto transform_AB = std::make_shared<SimilarityTransformVariable>(
        0, Eigen::Vector3d(3.0, -2.0, 1.5), dcm_AB, 1.8);
    auto rot_AB = std::make_shared<RotationVariable>(1, dcm_AB);

    auto pose_A = std::make_shared<PoseVariable>(
        3, Eigen::Vector3d(4.2, -1.1, 2.3), ExpMapSO3(Eigen::Vector3d(0.1, 0.3, -0.2)));
    auto pose_B = std::make_shared<PoseVariable>(
        4, Eigen::Vector3d(0.8, 0.5, -0.3), ExpMapSO3(Eigen::Vector3d(-0.2, 0.4, 0.15)));
    auto gps_A = std::make_shared<PositionVariable>(5, Eigen::Vector3d(5.1, -0.6, 2.0));
    auto gen_B = std::make_shared<GenericVariable>(6, Eigen::Vector3d(0.9, 0.4, -0.2));
    auto rot_A = std::make_shared<RotationVariable>(7, ExpMapSO3(Eigen::Vector3d(-0.15, 0.2, 0.35)));
    auto bad_gen = std::make_shared<GenericVariable>(8, Eigen::Vector2d(1.0, 2.0));

    auto check_jacobians = [](CoordinateTransformFactor& fac) {
        std::vector<Eigen::MatrixXd> J_analytic;
        std::vector<Eigen::MatrixXd> J_numeric;
        fac.compute_jacobians(J_analytic);
        fac.compute_numerical_jacobians(J_numeric);
        REQUIRE(J_analytic.size() == J_numeric.size());
        for (size_t i = 0; i < J_analytic.size(); ++i) {
            CAPTURE(i);
            REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
            REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
            REQUIRE((J_analytic[i] - J_numeric[i]).norm() < 1e-5);
        }
    };

    SECTION("PositionOnly accepts PositionVariable + PoseVariable and 3D GenericVariable")
    {
        CoordinateTransformFactor f_gps(10, transform_AB.get(),
                                        gps_A.get(), pose_B.get(), 0.5, CoordinateTransformType::PositionOnly);
        REQUIRE(f_gps.residual_size() == 3);
        REQUIRE(f_gps.transform_type() == CoordinateTransformType::PositionOnly);
        REQUIRE(f_gps.type() == FactorType::coordinate_transform);
        check_jacobians(f_gps);

        CoordinateTransformFactor f_gen(11, transform_AB.get(),
                                        pose_A.get(), gen_B.get(), 0.75, CoordinateTransformType::PositionOnly);
        REQUIRE(f_gen.residual_size() == 3);
        check_jacobians(f_gen);
    }

    SECTION("RotationOnly accepts RotationVariable or SimilarityTransformVariable with PoseVariable")
    {
        CoordinateTransformFactor f_rot(12, rot_AB.get(), rot_A.get(), pose_B.get(), 0.25);
        REQUIRE(f_rot.residual_size() == 3);
        REQUIRE(f_rot.transform_type() == CoordinateTransformType::RotationOnly);
        REQUIRE(f_rot.variables().size() == 3);
        check_jacobians(f_rot);

        CoordinateTransformFactor f_sim_rot(120, transform_AB.get(), pose_A.get(), pose_B.get(),
                                            0.25, CoordinateTransformType::RotationOnly);
        REQUIRE(f_sim_rot.residual_size() == 3);
        check_jacobians(f_sim_rot);
    }

    SECTION("PositionAndRotation transforms full PoseVariable with separate position and angle sigmas")
    {
        CoordinateTransformFactor f_full(13, transform_AB.get(),
                                         pose_A.get(), pose_B.get(), 0.5,
                                         CoordinateTransformType::PositionAndRotation, 0.2);
        REQUIRE(f_full.residual_size() == 6);
        REQUIRE(f_full.transform_type() == CoordinateTransformType::PositionAndRotation);
        check_jacobians(f_full);
    }

    SECTION("Invalid variable combinations throw std::invalid_argument")
    {
        REQUIRE_THROWS_AS(
            CoordinateTransformFactor(14, transform_AB.get(),
                                      pose_A.get(), bad_gen.get(), 0.5, CoordinateTransformType::PositionOnly),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            CoordinateTransformFactor(15, rot_AB.get(), gps_A.get(), pose_B.get(), 0.5),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            CoordinateTransformFactor(16, transform_AB.get(),
                                      gps_A.get(), pose_B.get(), 0.5, CoordinateTransformType::PositionAndRotation, 0.2),
            std::invalid_argument);
    }
}

TEST_CASE("TrapezoidalIntegrationFactor: residual, Jacobians, and PoseVariable slice", "[kinematics][factor]")
{
    // Constant acceleration: p2 = p1 + v1*dt + 0.5*a*dt^2, v2 = v1 + a*dt -> exact zero residual
    const double dt = 1.4;
    const Eigen::Vector3d p1(1.0, -2.0, 3.0);
    const Eigen::Vector3d v1(2.0, 0.5, -1.0);
    const Eigen::Vector3d a(0.4, -0.8, -9.81);
    const Eigen::Vector3d v2 = v1 + a * dt;
    const Eigen::Vector3d p2 = p1 + v1 * dt + 0.5 * a * dt * dt;

    auto pos1 = std::make_shared<PositionVariable>(0, p1);
    auto pos2 = std::make_shared<PositionVariable>(1, p2);
    auto vel1 = std::make_shared<GenericVariable>(2, v1);
    auto vel2 = std::make_shared<GenericVariable>(3, v2);

    TrapezoidalIntegrationFactor exact_factor(10, pos1.get(), pos2.get(), vel1.get(), vel2.get(), dt, 0.25);
    REQUIRE(exact_factor.compute_residual().norm() < 1e-12);

    // Non-zero residual on 6D PoseVariable with initial_index = 0
    auto pose1 = std::make_shared<PoseVariable>(4, p1, ExpMapSO3(Eigen::Vector3d(0.2, -0.3, 0.4)));
    auto pose2 = std::make_shared<PoseVariable>(5, p2 + Eigen::Vector3d(0.3, -0.2, 0.5),
                                                ExpMapSO3(Eigen::Vector3d(-0.1, 0.5, -0.2)));
    TrapezoidalIntegrationFactor pose_factor(11, pose1.get(), pose2.get(), vel1.get(), vel2.get(), dt, 0.3, 0);

    std::vector<Eigen::MatrixXd> J_analytic, J_numeric;
    pose_factor.compute_jacobians(J_analytic);
    ComputeNumericalJacobians(pose_factor, J_numeric);

    REQUIRE(J_analytic.size() == 4);
    for (size_t i = 0; i < J_analytic.size(); ++i) {
        REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-6));
    }
    // Rotation columns [3..5] must be zero
    REQUIRE(J_analytic[0].block<3, 3>(0, 3).isZero(1e-12));
    REQUIRE(J_analytic[1].block<3, 3>(0, 3).isZero(1e-12));

    // Invalid inputs throw
    REQUIRE_THROWS_AS(TrapezoidalIntegrationFactor(12, pos1.get(), pos1.get(), vel1.get(), vel2.get(), dt, 1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(TrapezoidalIntegrationFactor(13, pos1.get(), pos2.get(), vel1.get(), vel2.get(), 0.0, 1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(TrapezoidalIntegrationFactor(14, pos1.get(), pos2.get(), vel1.get(), vel2.get(), dt, 0.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(TrapezoidalIntegrationFactor(15, pos1.get(), pos2.get(), vel1.get(), vel2.get(), dt, 1.0, 1),
                      std::invalid_argument);
}

TEST_CASE("LinearDifferenceFactor: analytical vs numerical Jacobians", "[kinematics][factor]")
{
    auto pose1 = std::make_shared<PoseVariable>(0, Eigen::Vector3d(1.0, 2.0, 3.0),
                                                ExpMapSO3(Eigen::Vector3d(0.1, -0.2, 0.3)));
    auto pose2 = std::make_shared<PoseVariable>(1, Eigen::Vector3d(2.5, 1.0, 4.5),
                                                ExpMapSO3(Eigen::Vector3d(-0.3, 0.1, 0.2)));

    // Explicit delta on PoseVariable position slice [0..2]
    Eigen::Vector3d delta(0.5, -0.25, 1.0);
    LinearDifferenceFactor delta_factor(0, pose1.get(), pose2.get(), delta, 0.4, 0);

    std::vector<Eigen::MatrixXd> J_analytic, J_numeric;
    delta_factor.compute_jacobians(J_analytic);
    ComputeNumericalJacobians(delta_factor, J_numeric);
    for (size_t i = 0; i < J_analytic.size(); ++i) {
        REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-6));
    }

    // Zero-delta smoothness overload
    LinearDifferenceFactor smooth_factor(1, pose1.get(), pose2.get(), 0.5, 0, 3);
    REQUIRE(is_approx_equal(smooth_factor.compute_residual(),
                            (1.0 / 0.5) * (pose2->pos_W() - pose1->pos_W()), 1e-12));

    REQUIRE_THROWS_AS(LinearDifferenceFactor(2, pose1.get(), pose1.get(), delta, 1.0), std::invalid_argument);
    REQUIRE_THROWS_AS(LinearDifferenceFactor(3, pose1.get(), pose2.get(), delta, -1.0), std::invalid_argument);
}

TEST_CASE("OrientationBetweenFactor: PoseVariable and RotationVariable Jacobians", "[kinematics][factor]")
{
    const Eigen::Matrix3d R1 = ExpMapSO3(Eigen::Vector3d(0.3, -0.4, 0.2));
    const Eigen::Vector3d omega_C(0.15, -0.25, 0.4);
    const double dt = 0.8;
    const Eigen::Matrix3d dcm_21_expected = ExpMapSO3(-omega_C * dt);
    const Eigen::Matrix3d R2_exact = dcm_21_expected * R1;
    const Eigen::Matrix3d R2_perturbed = ExpMapSO3(Eigen::Vector3d(0.08, -0.05, 0.12)) * R2_exact;

    SECTION("PoseVariable")
    {
        auto p1 = std::make_shared<PoseVariable>(0, Eigen::Vector3d(1, 2, 3), R1);
        auto p2_exact = std::make_shared<PoseVariable>(1, Eigen::Vector3d(4, 5, 6), R2_exact);
        OrientationBetweenFactor exact_factor(0, p1.get(), p2_exact.get(), dcm_21_expected, 0.2);
        REQUIRE(exact_factor.compute_residual().norm() < 1e-12);

        auto p2 = std::make_shared<PoseVariable>(2, Eigen::Vector3d(4, 5, 6), R2_perturbed);
        OrientationBetweenFactor factor(1, p1.get(), p2.get(), dcm_21_expected, 0.2);

        std::vector<Eigen::MatrixXd> J_analytic, J_numeric;
        factor.compute_jacobians(J_analytic);
        ComputeNumericalJacobians(factor, J_numeric);
        for (size_t i = 0; i < J_analytic.size(); ++i) {
            REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-5));
        }
        REQUIRE(J_analytic[0].block<3, 3>(0, 0).isZero(1e-12));
        REQUIRE(J_analytic[1].block<3, 3>(0, 0).isZero(1e-12));
    }

    SECTION("RotationVariable")
    {
        auto r1 = std::make_shared<RotationVariable>(0, R1);
        auto r2 = std::make_shared<RotationVariable>(1, R2_perturbed);
        OrientationBetweenFactor factor(0, r1.get(), r2.get(), dcm_21_expected, 0.3);

        std::vector<Eigen::MatrixXd> J_analytic, J_numeric;
        factor.compute_jacobians(J_analytic);
        ComputeNumericalJacobians(factor, J_numeric);
        for (size_t i = 0; i < J_analytic.size(); ++i) {
            REQUIRE(is_approx_equal(J_analytic[i], J_numeric[i], 1e-5));
        }
    }

    SECTION("Rejects non-orientation variables")
    {
        auto pos1 = std::make_shared<PositionVariable>(0, Eigen::Vector3d::Zero());
        auto pos2 = std::make_shared<PositionVariable>(1, Eigen::Vector3d::UnitX());
        REQUIRE_THROWS_AS(OrientationBetweenFactor(0, pos1.get(), pos2.get()), std::invalid_argument);
    }
}


TEST_CASE("Factor noise model: scalar, diagonal, covariance, and information weighting", "[factor][noise]")
{
    SECTION("Correlated full-rank covariance fusion matches exact analytical Gaussian posterior")
    {
        auto graph = std::make_shared<FactorGraph>();
        auto x = graph->emplace_variable<PositionVariable>(Eigen::Vector3d::Zero());

        const Eigen::Vector3d z1(2.0, -1.0, 3.0);
        const Eigen::Vector3d z2(3.5, 0.5, 1.5);

        const Eigen::Matrix3d R1 = ExpMapSO3(Eigen::Vector3d(0.3, -0.5, 0.7));
        const Eigen::Matrix3d R2 = ExpMapSO3(Eigen::Vector3d(-0.4, 0.8, -0.2));
        const Eigen::Matrix3d cov1 = R1 * Eigen::Vector3d(0.04, 0.25, 1.0).asDiagonal() * R1.transpose();
        const Eigen::Matrix3d cov2 = R2 * Eigen::Vector3d(0.50, 0.09, 0.16).asDiagonal() * R2.transpose();

        auto f1 = graph->emplace_factor<GenericPriorFactor>(x.get(), z1, 1.0);
        auto f2 = graph->emplace_factor<GenericPriorFactor>(x.get(), z2, 1.0);
        f1->set_covariance(cov1);
        f2->set_information(cov2.inverse());

        REQUIRE(f1->has_matrix_weight());
        REQUIRE(f2->has_matrix_weight());

        // Analytical Jacobians under matrix weighting match numerical Jacobians
        std::vector<Eigen::MatrixXd> J_a, J_n;
        f1->compute_jacobians(J_a);
        ComputeNumericalJacobians(*f1, J_n);
        REQUIRE(is_approx_equal(J_a[0], J_n[0], 1e-6));

        graph->finalize_structure();
        OptimizerSettings settings;
        settings.method = OptimizerMethod::GaussNewton;
        settings.verbose = false;
        SparseOptimizer opt;
        opt.setup(graph, settings);
        opt.optimize();
        REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);

        // Exact closed-form Gaussian fusion
        const Eigen::Matrix3d info_post = cov1.inverse() + cov2.inverse();
        const Eigen::Matrix3d cov_post_expected = info_post.inverse();
        const Eigen::Vector3d x_expected = cov_post_expected * (cov1.inverse() * z1 + cov2.inverse() * z2);

        REQUIRE(is_approx_equal(x->pos_W(), x_expected, 1e-8));

        opt.prepare_to_estimate_covariances();
        bool cov_valid = false;
        const Eigen::MatrixXd cov_post = opt.estimate_covariance(x.get(), cov_valid);
        REQUIRE(cov_valid);
        REQUIRE(is_approx_equal(cov_post, cov_post_expected, 1e-8));
    }

    SECTION("Rank-deficient positive semi-definite information matrix constrains observed subspace")
    {
        auto graph = std::make_shared<FactorGraph>();
        auto x = graph->emplace_variable<PositionVariable>(Eigen::Vector3d::Zero());

        const Eigen::Matrix3d R = ExpMapSO3(Eigen::Vector3d(0.4, -0.3, 0.6));
        const Eigen::Vector3d target(1.0, 2.0, 3.0);
        // Rank-2 information matrix: tightly constrains axes 0 and 1, zero info along axis 2
        const Eigen::Matrix3d info_psd = R * Eigen::Vector3d(100.0, 25.0, 0.0).asDiagonal() * R.transpose();

        auto f_psd = graph->emplace_factor<GenericPriorFactor>(x.get(), target, 1.0);
        f_psd->set_information(info_psd);

        // Weak isotropic anchor to make the 3rd direction observable
        const Eigen::Vector3d anchor(4.0, -2.0, 5.0);
        graph->emplace_factor<GenericPriorFactor>(x.get(), anchor, 1.0);

        graph->finalize_structure();
        OptimizerSettings settings;
        settings.method = OptimizerMethod::GaussNewton;
        settings.verbose = false;
        SparseOptimizer opt;
        opt.setup(graph, settings);
        opt.optimize();
        REQUIRE(opt.current_stats_.status == OptimizerStatus::SUCCESS);

        const Eigen::Matrix3d info_total = info_psd + Eigen::Matrix3d::Identity();
        const Eigen::Vector3d expected = info_total.inverse() * (info_psd * target + anchor);
        REQUIRE(is_approx_equal(x->pos_W(), expected, 1e-8));
    }

    SECTION("Most recent noise setter overrides previous noise model")
    {
        auto pose = std::make_shared<PoseVariable>(0, Eigen::Vector3d(1.0, 2.0, 3.0), Eigen::Matrix3d::Identity());
        auto factor = std::make_shared<PosePositionPriorFactor>(0, pose.get(), Eigen::Vector3d::Zero(), 2.0);
        REQUIRE(is_approx_equal(factor->compute_residual(), Eigen::Vector3d(0.5, 1.0, 1.5), 1e-12));

        // Override scalar with diagonal sigmas
        factor->set_sigmas(Eigen::Vector3d(1.0, 2.0, 4.0));
        REQUIRE(!factor->has_matrix_weight());
        REQUIRE(is_approx_equal(factor->compute_residual(), Eigen::Vector3d(1.0, 1.0, 0.75), 1e-12));

        // Override diagonal with full covariance
        const Eigen::Matrix3d cov = Eigen::Vector3d(4.0, 9.0, 16.0).asDiagonal();
        factor->set_covariance(cov);
        REQUIRE(factor->has_matrix_weight());
        REQUIRE(is_approx_equal(factor->compute_residual(), Eigen::Vector3d(0.5, 2.0 / 3.0, 0.75), 1e-12));

        // Override covariance back to scalar sigma
        factor->set_sigma(0.5);
        REQUIRE(!factor->has_matrix_weight());
        REQUIRE(is_approx_equal(factor->compute_residual(), Eigen::Vector3d(2.0, 4.0, 6.0), 1e-12));

        // Override scalar with direct sqrt-information matrix
        Eigen::Matrix3d L = 2.0 * Eigen::Matrix3d::Identity();
        L(0, 1) = 1.0;
        factor->set_sqrt_information(L);
        REQUIRE(factor->has_matrix_weight());
        REQUIRE(is_approx_equal(factor->compute_residual(), L * Eigen::Vector3d(1.0, 2.0, 3.0), 1e-12));
    }

    SECTION("Invalid noise parameters throw std::invalid_argument")
    {
        auto x = std::make_shared<PositionVariable>(0, Eigen::Vector3d::Zero());
        auto factor = std::make_shared<GenericPriorFactor>(0, x.get(), Eigen::Vector3d::Zero(), 1.0);

        REQUIRE_THROWS_AS(factor->set_sigma(0.0), std::invalid_argument);
        REQUIRE_THROWS_AS(factor->set_sigma(-1.0), std::invalid_argument);
        REQUIRE_THROWS_AS(factor->set_sigmas(Eigen::Vector2d(1.0, 1.0)), std::invalid_argument);
        REQUIRE_THROWS_AS(factor->set_sigmas(Eigen::Vector3d(1.0, 0.0, 1.0)), std::invalid_argument);

        REQUIRE_THROWS_AS(factor->set_covariance(Eigen::Matrix2d::Identity()), std::invalid_argument);
        Eigen::Matrix3d asym = Eigen::Matrix3d::Identity();
        asym(0, 1) = 0.5;
        REQUIRE_THROWS_AS(factor->set_covariance(asym), std::invalid_argument);
        Eigen::Matrix3d semi_def = Eigen::Vector3d(1.0, 1.0, 0.0).asDiagonal();
        REQUIRE_THROWS_AS(factor->set_covariance(semi_def), std::invalid_argument);

        Eigen::Matrix3d indef = Eigen::Vector3d(1.0, 1.0, -0.5).asDiagonal();
        REQUIRE_THROWS_AS(factor->set_information(indef), std::invalid_argument);
        REQUIRE_THROWS_AS(factor->set_sqrt_information(Eigen::Matrix2d::Identity()), std::invalid_argument);
    }
}


TEST_CASE("PosePriorFactor and PoseBetweenFactor: 6-DOF residuals, Jacobians, and covariance", "[factor][pose]")
{
    const Eigen::Vector3d pos_a(1.0, -2.0, 3.0);
    const Eigen::Matrix3d dcm_a = ExpMapSO3(Eigen::Vector3d(0.2, -0.3, 0.4));
    const Eigen::Vector3d pos_b(3.5, -1.2, 4.1);
    const Eigen::Matrix3d dcm_b = ExpMapSO3(Eigen::Vector3d(-0.1, 0.25, 0.55));

    auto pose_a = std::make_shared<PoseVariable>(0, pos_a, dcm_a);
    auto pose_b = std::make_shared<PoseVariable>(1, pos_b, dcm_b);

    SECTION("PosePriorFactor analytical Jacobian matches numerical with correlated 6x6 covariance")
    {
        const Eigen::Vector3d pos_prior(1.2, -1.7, 2.8);
        const Eigen::Matrix3d dcm_prior = ExpMapSO3(Eigen::Vector3d(0.25, -0.2, 0.32));
        PosePriorFactor factor(0, pose_a.get(), pos_prior, dcm_prior, 0.5, 0.1);
        REQUIRE(factor.residual_size() == 6);
        REQUIRE(factor.type() == FactorType::pose_prior);
        REQUIRE(factor.type_name() == "pose_prior");

        // Verify correlated 6x6 covariance
        Eigen::Matrix<double, 6, 6> A = Eigen::Matrix<double, 6, 6>::Identity();
        A(0, 3) = 0.2; A(1, 4) = -0.15; A(2, 5) = 0.1; A(0, 1) = 0.3;
        const Eigen::Matrix<double, 6, 6> cov = A * A.transpose() * 0.25;
        factor.set_covariance(cov);

        std::vector<Eigen::MatrixXd> J_a, J_n;
        factor.compute_jacobians(J_a);
        ComputeNumericalJacobians(factor, J_n);
        REQUIRE(J_a.size() == 1);
        REQUIRE(is_approx_equal(J_a[0], J_n[0], 1e-5));
    }

    SECTION("PoseBetweenFactor analytical Jacobians match numerical (world and local frame)")
    {
        for (bool local_frame : {false, true}) {
            const Eigen::Vector3d meas_pos = local_frame
                ? Eigen::Vector3d(dcm_a * (pos_b - pos_a) + Eigen::Vector3d(0.15, -0.2, 0.1))
                : Eigen::Vector3d((pos_b - pos_a) + Eigen::Vector3d(0.15, -0.2, 0.1));
            const Eigen::Matrix3d meas_rot = dcm_a * dcm_b.transpose() * ExpMapSO3(Eigen::Vector3d(0.08, -0.05, 0.06));
            auto between = std::make_shared<PoseVariable>(2, meas_pos, meas_rot);

            PoseBetweenFactor factor(1, pose_a.get(), pose_b.get(), between.get(), 0.3, 0.08, local_frame);
            REQUIRE(factor.residual_size() == 6);
            REQUIRE(factor.type() == FactorType::pose_between);
            REQUIRE(factor.type_name() == "pose_between");

            std::vector<Eigen::MatrixXd> J_a, J_n;
            factor.compute_jacobians(J_a);
            ComputeNumericalJacobians(factor, J_n);
            REQUIRE(J_a.size() == 3);
            for (size_t i = 0; i < 3; ++i) {
                REQUIRE(is_approx_equal(J_a[i], J_n[i], 1e-5));
            }
        }
    }
}
