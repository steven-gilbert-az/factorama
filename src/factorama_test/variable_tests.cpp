#include <catch2/catch_test_macros.hpp>
#include <Eigen/Dense>

#include "factorama_test/test_utils.hpp"

#include "factorama/numerical_jacobian.hpp"
#include "factorama/generic_variable.hpp"
#include "factorama/inverse_range_variable.hpp"
#include "factorama/position_variable.hpp"
#include "factorama/plane_variable.hpp"
#include "factorama/pose_2d_variable.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/similarity_transform_variable.hpp"
#include "factorama/rotation_variable.hpp"


using namespace factorama;


TEST_CASE("PoseVariable apply_increment")
{
    // Initial pose: zero translation, small rotation about X axis
    Eigen::Matrix<double, 6, 1> init_pose;
    init_pose << 0, 0, 0, 0.1, 0, 0;

    // Increment: translation + rotation about Y axis
    Eigen::Matrix<double, 6, 1> dx;
    dx << 1, 2, 3, 0, 0.2, 0;

    // PoseVariable using SO(3) manifold
    PoseVariable pose_so3(1, init_pose);
    pose_so3.apply_increment(dx);

    // Compute expected rotation update: R_new = exp(dR) * R_old
    Eigen::Matrix3d R_init = ExpMapSO3(init_pose.tail<3>());
    Eigen::Matrix3d R_updated = ExpMapSO3(dx.tail<3>()) * R_init;
    Eigen::Vector3d expected_rot = LogMapSO3(R_updated);

    Eigen::Matrix<double, 6, 1> expected_so3;
    expected_so3.head<3>() = init_pose.head<3>() + dx.head<3>();
    expected_so3.tail<3>() = expected_rot;

    REQUIRE(is_approx_equal(pose_so3.value().head<3>(), expected_so3.head<3>()));
    REQUIRE(is_approx_equal(pose_so3.value().tail<3>(), expected_so3.tail<3>()));
}


TEST_CASE("RotationVariable apply_increment")
{
    // Initial rotation: 45 degrees about Z axis
    Eigen::Matrix3d R_init = Eigen::AngleAxisd(PI / 4, Eigen::Vector3d::UnitZ()).toRotationMatrix();

    // Rotation increment: 30 degrees about Y axis
    Eigen::Vector3d dx(0, PI / 6, 0);

    // RotationVariable using SO(3) manifold
    RotationVariable rot_so3(1, R_init);
    rot_so3.apply_increment(dx);

    Eigen::Matrix3d expected_R_so3 = ExpMapSO3(dx) * R_init;
    Eigen::Vector3d expected_vec_so3 = LogMapSO3(expected_R_so3);

    REQUIRE(is_approx_equal(rot_so3.value(), expected_vec_so3));
    REQUIRE(is_approx_equal(rot_so3.rotation(), expected_R_so3));
}


TEST_CASE("Variable clone() method behaves correctly", "[variable][clone]")
{
    SECTION("PoseVariable clone test")
    {
        // Create original pose variable
        Eigen::Matrix<double, 6, 1> pose_init;
        pose_init << 1.0, 2.0, 3.0, 0.1, 0.2, 0.3;
        auto original = std::make_shared<PoseVariable>(42, pose_init);
        original->set_constant(true);

        // Clone the variable
        auto cloned_base = original->clone();
        auto cloned = std::dynamic_pointer_cast<PoseVariable>(cloned_base);

        REQUIRE(cloned != nullptr);
        REQUIRE(cloned != original); // Different objects

        // Verify all properties are copied correctly
        REQUIRE(cloned->id() == original->id());
        REQUIRE(cloned->size() == original->size());
        REQUIRE(is_approx_equal(cloned->value(), original->value()));
        REQUIRE(is_approx_equal(cloned->pos_W(), original->pos_W()));
        REQUIRE(is_approx_equal(cloned->dcm_CW(), original->dcm_CW()));
        REQUIRE(cloned->is_constant() == original->is_constant());

        // Verify independent modification
        Eigen::Matrix<double, 6, 1> increment;
        increment << 0.1, 0.1, 0.1, 0.01, 0.01, 0.01;

        cloned->set_constant(false);
        cloned->apply_increment(increment);

        // Original should be unchanged
        REQUIRE(is_approx_equal(original->value(), pose_init));
        REQUIRE(original->is_constant() == true);

        // Clone should be modified
        REQUIRE(!is_approx_equal(cloned->value(), original->value()));
        REQUIRE(cloned->is_constant() == false);
    }

    SECTION("PositionVariable clone test")
    {
        // Create original landmark variable
        Eigen::Vector3d pos_init(5.0, -2.0, 1.5);
        auto original = std::make_shared<PositionVariable>(123, pos_init);
        original->set_constant(true);

        // Clone the variable
        auto cloned_base = original->clone();
        auto cloned = std::dynamic_pointer_cast<PositionVariable>(cloned_base);

        REQUIRE(cloned != nullptr);
        REQUIRE(cloned != original); // Different objects

        // Verify all properties are copied correctly
        REQUIRE(cloned->id() == original->id());
        REQUIRE(cloned->size() == original->size());
        REQUIRE(is_approx_equal(cloned->value(), original->value()));
        REQUIRE(is_approx_equal(cloned->pos_W(), original->pos_W()));
        REQUIRE(cloned->is_constant() == original->is_constant());

        // Verify independent modification
        Eigen::Vector3d increment(0.2, -0.3, 0.1);

        cloned->set_constant(false);
        cloned->apply_increment(increment);

        // Original should be unchanged
        REQUIRE(is_approx_equal(original->pos_W(), pos_init));
        REQUIRE(original->is_constant() == true);

        // Clone should be modified
        REQUIRE(!is_approx_equal(cloned->pos_W(), original->pos_W()));
        REQUIRE(cloned->is_constant() == false);
    }

    SECTION("InverseRangeVariable clone test")
    {
        // Create original inverse range variable
        Eigen::Vector3d origin_W(1.0, 0.0, -1.0);
        Eigen::Vector3d bearing_W(1.0, 1.0, 0.0); // Will be normalized
        double initial_range = 5.0;
        auto original = std::make_shared<InverseRangeVariable>(456, origin_W, bearing_W, initial_range);
        original->set_constant(true);

        // Clone the variable
        auto cloned_base = original->clone();
        auto cloned = std::dynamic_pointer_cast<InverseRangeVariable>(cloned_base);

        REQUIRE(cloned != nullptr);
        REQUIRE(cloned != original); // Different objects

        // Verify all properties are copied correctly
        REQUIRE(cloned->id() == original->id());
        REQUIRE(cloned->size() == original->size());
        REQUIRE(is_approx_equal(cloned->value(), original->value()));
        REQUIRE(is_approx_equal(cloned->origin_pos_W(), original->origin_pos_W()));
        REQUIRE(is_approx_equal(cloned->bearing_W(), original->bearing_W()));
        REQUIRE(is_approx_equal(cloned->pos_W(), original->pos_W()));
        REQUIRE(std::abs(cloned->inverse_range() - original->inverse_range()) < precision_tol);
        REQUIRE(cloned->is_constant() == original->is_constant());

        // Verify independent modification
        Eigen::VectorXd increment(1);
        increment[0] = -0.05; // Small change in inverse range

        cloned->set_constant(false);
        cloned->apply_increment(increment);

        // Original should be unchanged
        REQUIRE(std::abs(original->inverse_range() - 1.0 / initial_range) < precision_tol);
        REQUIRE(original->is_constant() == true);

        // Clone should be modified
        REQUIRE(std::abs(cloned->inverse_range() - original->inverse_range()) > 1e-8);
        REQUIRE(cloned->is_constant() == false);
    }

    SECTION("RotationVariable clone test")
    {
        // Create original extrinsic rotation variable
        Eigen::Matrix3d dcm_CE = Eigen::AngleAxisd(PI / 4, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        auto original = std::make_shared<RotationVariable>(789, dcm_CE);
        original->set_constant(true);

        // Clone the variable
        auto cloned_base = original->clone();
        auto cloned = std::dynamic_pointer_cast<RotationVariable>(cloned_base);

        REQUIRE(cloned != nullptr);
        REQUIRE(cloned != original); // Different objects

        // Verify all properties are copied correctly
        REQUIRE(cloned->id() == original->id());
        REQUIRE(cloned->size() == original->size());
        REQUIRE(is_approx_equal(cloned->value(), original->value()));
        REQUIRE(is_approx_equal(cloned->rotation(), original->rotation()));
        REQUIRE(cloned->is_constant() == original->is_constant());

        // Verify independent modification
        Eigen::Vector3d increment(0.05, -0.03, 0.02);

        cloned->set_constant(false);
        cloned->apply_increment(increment);

        // Original should be unchanged
        REQUIRE(is_approx_equal(original->rotation(), dcm_CE));
        REQUIRE(original->is_constant() == true);

        // Clone should be modified
        REQUIRE(!is_approx_equal(cloned->rotation(), original->rotation()));
        REQUIRE(cloned->is_constant() == false);
    }

    SECTION("Clone preserves polymorphic behavior")
    {
        // Test that cloned variables work correctly in polymorphic contexts
        std::vector<std::shared_ptr<Variable>> variables;

        // Create original variables
        auto pose = std::make_shared<PoseVariable>(1, Eigen::Matrix<double, 6, 1>::Zero());
        auto landmark = std::make_shared<PositionVariable>(2, Eigen::Vector3d(1, 0, 0));
        auto inv_range =
            std::make_shared<InverseRangeVariable>(3, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 2.0);
        auto extrinsic = std::make_shared<RotationVariable>(4, Eigen::Matrix3d::Identity());

        variables.push_back(pose);
        variables.push_back(landmark);
        variables.push_back(inv_range);
        variables.push_back(extrinsic);

        // Clone all variables
        std::vector<std::shared_ptr<Variable>> cloned_variables;
        for (const auto& var : variables) {
            cloned_variables.push_back(var->clone());
        }

        // Verify polymorphic behavior works
        REQUIRE(cloned_variables.size() == variables.size());

        for (size_t i = 0; i < variables.size(); ++i) {
            auto& original = variables[i];
            auto& cloned = cloned_variables[i];

            REQUIRE(cloned->id() == original->id());
            REQUIRE(cloned->type() == original->type());
            REQUIRE(cloned->size() == original->size());
            REQUIRE(is_approx_equal(cloned->value(), original->value()));
            REQUIRE(cloned->name() == original->name());
            REQUIRE(cloned != original); // Different objects
        }
    }
}


TEST_CASE("PlaneVariable basic properties", "[plane][variable]")
{
    // Create plane with normal (0, 0, 1) at distance 5
    Eigen::Vector3d normal(0.0, 0.0, 1.0);
    PlaneVariable plane(1, normal, 5.0);

    REQUIRE(plane.id() == 1);
    REQUIRE(plane.size() == 4);
    REQUIRE(is_approx_equal(plane.unit_vector(), normal));
    REQUIRE(std::abs(plane.distance_from_origin() - 5.0) < precision_tol);

    // Test with non-normalized normal
    Eigen::Vector3d unnormalized(3.0, 4.0, 0.0);
    PlaneVariable plane2(2, unnormalized, -2.0);
    REQUIRE(std::abs(plane2.unit_vector().norm() - 1.0) < precision_tol);
}


TEST_CASE("PlaneVariable distance_from_point", "[plane][variable]")
{
    // XY plane at origin (normal = [0, 0, 1], distance = 0)
    Eigen::Vector3d normal(0.0, 0.0, 1.0);
    PlaneVariable plane(1, normal, 0.0);

    Eigen::Vector3d point_on_plane(1.0, 2.0, 0.0);
    REQUIRE(std::abs(plane.distance_from_point(point_on_plane)) < precision_tol);

    Eigen::Vector3d point_above(1.0, 2.0, 3.0);
    REQUIRE(std::abs(plane.distance_from_point(point_above) - 3.0) < precision_tol);

    Eigen::Vector3d point_below(1.0, 2.0, -2.5);
    REQUIRE(std::abs(plane.distance_from_point(point_below) + 2.5) < precision_tol);
}


TEST_CASE("PlaneVariable apply_increment", "[plane][variable]")
{
    Eigen::Vector3d normal(0.0, 0.0, 1.0);
    PlaneVariable plane(1, normal, 2.0);

    // Increment normal and distance
    Eigen::Vector4d dx;
    dx << 0.1, 0.05, 0.0, 1.5;
    plane.apply_increment(dx);

    // Normal should still be unit length
    REQUIRE(std::abs(plane.unit_vector().norm() - 1.0) < precision_tol);

    // Distance should increase by 1.5
    REQUIRE(std::abs(plane.distance_from_origin() - 3.5) < precision_tol);

    // Value should be consistent
    REQUIRE(is_approx_equal(plane.value().head<3>(), plane.unit_vector()));
    REQUIRE(std::abs(plane.value()(3) - plane.distance_from_origin()) < precision_tol);
}


TEST_CASE("PlaneVariable clone", "[plane][variable][clone]")
{
    Eigen::Vector3d normal(1.0, 1.0, 1.0);
    auto original = std::make_shared<PlaneVariable>(42, normal, -3.5);
    original->set_constant(true);

    auto cloned = std::dynamic_pointer_cast<PlaneVariable>(original->clone());

    REQUIRE(cloned != nullptr);
    REQUIRE(cloned != original);
    REQUIRE(cloned->id() == original->id());
    REQUIRE(is_approx_equal(cloned->value(), original->value()));
    REQUIRE(cloned->is_constant() == original->is_constant());

    // Modify clone
    Eigen::Vector4d dx;
    dx << 0.2, 0.1, 0.0, 1.0;
    cloned->set_constant(false);
    cloned->apply_increment(dx);

    // Original should be unchanged
    REQUIRE(is_approx_equal(original->unit_vector(), normal.normalized()));
    REQUIRE(std::abs(original->distance_from_origin() + 3.5) < precision_tol);
    REQUIRE(original->is_constant() == true);
}


TEST_CASE("Pose2DVariable basic properties", "[pose_2d][variable]")
{
    // Create 2D pose at (1, 2) with 45 degree rotation
    Eigen::Vector3d initial_pose(1.0, 2.0, PI / 4);
    Pose2DVariable pose(1, initial_pose);

    REQUIRE(pose.id() == 1);
    REQUIRE(pose.size() == 3);
    REQUIRE(std::abs(pose.pos_2d()(0) - 1.0) < precision_tol);
    REQUIRE(std::abs(pose.pos_2d()(1) - 2.0) < precision_tol);
    REQUIRE(std::abs(pose.theta() - PI / 4) < precision_tol);

    // Test rotation matrix
    Eigen::Matrix2d R = pose.dcm_2d();
    double c = std::cos(PI / 4);
    double s = std::sin(PI / 4);
    Eigen::Matrix2d R_expected;
    R_expected << c, -s, s, c;
    REQUIRE(is_approx_equal(R, R_expected));
}


TEST_CASE("Pose2DVariable angle wrapping", "[pose_2d][variable]")
{
    // Test angle wrapping to [-π, π]
    Eigen::Vector3d pose1(0.0, 0.0, 2.0 * PI + 0.5);
    Pose2DVariable var1(1, pose1);
    REQUIRE(std::abs(var1.theta() - 0.5) < precision_tol);

    Eigen::Vector3d pose2(0.0, 0.0, -2.0 * PI - 0.3);
    Pose2DVariable var2(2, pose2);
    REQUIRE(std::abs(var2.theta() + 0.3) < precision_tol);

    // Test wrapping at exactly π
    Eigen::Vector3d pose3(0.0, 0.0, PI);
    Pose2DVariable var3(3, pose3);
    REQUIRE(std::abs(std::abs(var3.theta()) - PI) < precision_tol);
}


TEST_CASE("Pose2DVariable apply_increment", "[pose_2d][variable]")
{
    // Initial pose at (1, 2, π/6)
    Eigen::Vector3d initial_pose(1.0, 2.0, PI / 6);
    Pose2DVariable pose(1, initial_pose);

    // Apply increment: translation (0.5, -0.3) and rotation π/12
    Eigen::Vector3d dx(0.5, -0.3, PI / 12);
    pose.apply_increment(dx);

    // Check updated position
    REQUIRE(std::abs(pose.pos_2d()(0) - 1.5) < precision_tol);
    REQUIRE(std::abs(pose.pos_2d()(1) - 1.7) < precision_tol);

    // Check updated angle (should wrap if needed)
    double expected_theta = PI / 6 + PI / 12; // π/4
    REQUIRE(std::abs(pose.theta() - expected_theta) < precision_tol);
}


TEST_CASE("Pose2DVariable apply_increment with wrapping", "[pose_2d][variable]")
{
    // Start near π
    Eigen::Vector3d initial_pose(0.0, 0.0, PI - 0.1);
    Pose2DVariable pose(1, initial_pose);

    // Add increment that pushes past π
    Eigen::Vector3d dx(0.0, 0.0, 0.3);
    pose.apply_increment(dx);

    // Should wrap to negative side
    double expected_theta = PI + 0.2; // Should wrap to -(π - 0.2)
    // After wrapping: atan2(sin(π + 0.2), cos(π + 0.2))
    double wrapped = std::atan2(std::sin(expected_theta), std::cos(expected_theta));
    REQUIRE(std::abs(pose.theta() - wrapped) < precision_tol);
    REQUIRE(pose.theta() < 0); // Should be on negative side
}


TEST_CASE("Pose2DVariable clone", "[pose_2d][variable][clone]")
{
    Eigen::Vector3d initial_pose(1.5, -2.3, PI / 3);
    auto original = std::make_shared<Pose2DVariable>(42, initial_pose);
    original->set_constant(true);

    // Clone the variable
    auto cloned_base = original->clone();
    auto cloned = std::dynamic_pointer_cast<Pose2DVariable>(cloned_base);

    REQUIRE(cloned != nullptr);
    REQUIRE(cloned != original);

    // Verify all properties are copied correctly
    REQUIRE(cloned->id() == original->id());
    REQUIRE(cloned->size() == original->size());
    REQUIRE(is_approx_equal(cloned->value(), original->value()));
    REQUIRE(is_approx_equal(cloned->pos_2d(), original->pos_2d()));
    REQUIRE(std::abs(cloned->theta() - original->theta()) < precision_tol);
    REQUIRE(is_approx_equal(cloned->dcm_2d(), original->dcm_2d()));
    REQUIRE(cloned->is_constant() == original->is_constant());

    // Verify independent modification
    Eigen::Vector3d increment(0.1, 0.2, 0.05);
    cloned->set_constant(false);
    cloned->apply_increment(increment);

    // Original should be unchanged
    REQUIRE(is_approx_equal(original->value(), initial_pose));
    REQUIRE(original->is_constant() == true);
}


TEST_CASE("SimilarityTransformVariable basic properties, increment, and clone", "[variable][similarity_transform]")
{
    const Eigen::Vector3d t0(1.0, -2.0, 3.0);
    const Eigen::Matrix3d R0 = ExpMapSO3(Eigen::Vector3d(0.1, -0.2, 0.3));
    const double s0 = 2.5;

    SimilarityTransformVariable var(7, t0, R0, s0);
    REQUIRE(var.id() == 7);
    REQUIRE(var.size() == 7);
    REQUIRE(var.type() == VariableType::similarity_transform);
    REQUIRE(var.type_name() == "similarity_transform");
    REQUIRE((var.translation() - t0).norm() < 1e-12);
    REQUIRE((var.dcm_AB() - R0).norm() < 1e-12);
    REQUIRE(std::abs(var.scale() - s0) < 1e-12);
    REQUIRE(std::abs(var.log_scale() - std::log(s0)) < 1e-12);

    const Eigen::Vector3d p_B(0.5, -1.5, 2.0);
    REQUIRE((var.apply(p_B) - (s0 * R0 * p_B + t0)).norm() < 1e-12);

    // Apply increment: additive translation, left-perturbed SO(3), multiplicative scale (always > 0)
    Eigen::Matrix<double, 7, 1> dx;
    dx << 0.2, -0.3, 0.4, 0.05, -0.04, 0.06, -5.0; // large negative log-scale step still stays > 0!
    var.apply_increment(dx);
    REQUIRE((var.translation() - (t0 + dx.head<3>())).norm() < 1e-12);
    REQUIRE((var.dcm_AB() - ExpMapSO3(dx.segment<3>(3)) * R0).norm() < 1e-12);
    REQUIRE(var.scale() > 0.0);
    REQUIRE(std::abs(var.scale() - s0 * std::exp(-5.0)) < 1e-12);

    auto cloned = var.clone();
    REQUIRE(cloned->size() == 7);
    REQUIRE((cloned->value() - var.value()).norm() < 1e-12);

    REQUIRE_THROWS_AS(SimilarityTransformVariable(0, t0, R0, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(SimilarityTransformVariable(0, t0, R0, -1.0), std::invalid_argument);
}

namespace
{
    void VerifyVariableDifference(const Variable& base, const Eigen::VectorXd& dx, bool expect_identity_jacobian = true)
    {
        REQUIRE(dx.size() == base.size());

        // 1. Self-difference must be zero
        REQUIRE(base.difference_from(base).norm() < 1e-12);

        // 2. Forward round-trip: (base ⊕ dx) ⊟ base == dx
        auto moved = base.clone();
        moved->apply_increment(dx);
        const Eigen::VectorXd recovered_dx = moved->difference_from(base);
        if (expect_identity_jacobian) {
            REQUIRE((recovered_dx - dx).norm() < 1e-10);
        }

        // 3. Reverse round-trip: base ⊕ (moved ⊟ base) reproduces moved
        auto reconstructed = base.clone();
        reconstructed->apply_increment(recovered_dx);
        REQUIRE(reconstructed->difference_from(*moved).norm() < 1e-10);

        // 4. Local derivative at dx = 0 matches identity (for full-rank manifolds)
        const Eigen::MatrixXd J_num = ComputeNumericalDifferenceJacobian(base);
        if (expect_identity_jacobian) {
            REQUIRE((J_num - Eigen::MatrixXd::Identity(base.size(), base.size())).norm() < 1e-6);
        }
    }
} // namespace

TEST_CASE("Variable::difference_from round-trips with apply_increment across all variable types", "[variable][difference_from]")
{
    SECTION("PositionVariable") {
        PositionVariable v(1, Eigen::Vector3d(1.5, -2.3, 4.1));
        VerifyVariableDifference(v, Eigen::Vector3d(-0.4, 0.7, 1.2));
    }

    SECTION("GenericVariable") {
        Eigen::VectorXd x(5);
        x << 1.0, -2.0, 3.5, 0.2, -0.8;
        Eigen::VectorXd dx(5);
        dx << 0.3, 0.1, -0.5, 0.9, -0.2;
        GenericVariable v(2, x);
        VerifyVariableDifference(v, dx);
    }

    SECTION("InverseRangeVariable") {
        InverseRangeVariable v(3, Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(0.0, 0.0, 1.0), 5.0);
        Eigen::VectorXd dx(1);
        dx << 0.05;
        VerifyVariableDifference(v, dx);
    }

    SECTION("RotationVariable") {
        RotationVariable v(4, ExpMapSO3(Eigen::Vector3d(0.4, -0.6, 0.8)));
        VerifyVariableDifference(v, Eigen::Vector3d(-0.25, 0.35, -0.15));
    }

    SECTION("PoseVariable") {
        PoseVariable v(5, Eigen::Vector3d(2.0, -3.0, 5.0), ExpMapSO3(Eigen::Vector3d(0.3, -0.5, 0.7)));
        Eigen::Matrix<double, 6, 1> dx;
        dx << 0.6, -0.4, 0.8, 0.2, -0.35, 0.15;
        VerifyVariableDifference(v, dx);
    }

    SECTION("Pose2DVariable (including pi wrap-around)") {
        Pose2DVariable v(6, Eigen::Vector3d(1.0, -2.0, PI - 0.15));
        Eigen::Vector3d dx(0.5, -0.3, 0.4); // crosses +pi -> -pi boundary!
        VerifyVariableDifference(v, dx);
    }

    SECTION("SimilarityTransformVariable") {
        SimilarityTransformVariable v(7, Eigen::Vector3d(3.0, -1.0, 2.0),
                                      ExpMapSO3(Eigen::Vector3d(-0.4, 0.2, 0.6)), 1.8);
        Eigen::Matrix<double, 7, 1> dx;
        dx << -0.5, 0.8, 0.3, 0.15, -0.25, 0.3, -0.4;
        VerifyVariableDifference(v, dx);
    }

    SECTION("PlaneVariable (tangent-space consistency)") {
        const Eigen::Vector3d n = Eigen::Vector3d(1.0, 2.0, 3.0).normalized();
        PlaneVariable v(8, n, -4.5);
        // Pick a tangent increment orthogonal to n
        Eigen::Vector3d tangent = n.cross(Eigen::Vector3d::UnitX()).normalized() * 0.05;
        Eigen::Vector4d dx;
        dx << tangent, 0.25;
        VerifyVariableDifference(v, dx, /*expect_identity_jacobian=*/false);
        const Eigen::MatrixXd J_num = ComputeNumericalDifferenceJacobian(v);
        Eigen::Matrix4d expected = Eigen::Matrix4d::Identity();
        expected.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() - n * n.transpose();
        REQUIRE((J_num - expected).norm() < 1e-6);
    }
}
