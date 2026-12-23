#pragma once

#include <Eigen/Dense>

namespace factorama
{

    constexpr double PI = 3.14159265358979323846;

    /// Wrap an angle to [-π, π]
    double wrap_angle(double angle);

    /// Create skew-symmetric matrix from 3D vector
    Eigen::Matrix3d skew_symmetric(const Eigen::Vector3d& v);

    /// Unskew (vee operator) — recovers vector from skew-symmetric matrix
    Eigen::Vector3d unskew(const Eigen::Matrix3d& m);

    /// Exponential map from so(3) to SO(3)
    Eigen::Matrix3d ExpMapSO3(const Eigen::Vector3d& omega);

    /// Logarithm map from SO(3) to so(3)
    Eigen::Vector3d LogMapSO3(const Eigen::Matrix3d& R);

    /// Logarithm map from S2 tangent space at base_unit_vector to unit_vector
    Eigen::Vector3d LogMapS2(const Eigen::Vector3d& base_unit_vector, Eigen::Vector3d& unit_vector);

    /// Compute the inverse left Jacobian Jl_inv for SO(3) (for left-perturbation: log(exp(dtheta) * exp(omega)))
    Eigen::Matrix3d compute_inverse_left_jacobian_so3(const Eigen::Vector3d& omega);

    /// Compute the right Jacobian Jr for SO(3): maps an additive perturbation inside ExpMapSO3(omega + delta)
    /// to an equivalent right-multiplied rotation ExpMapSO3(omega) * ExpMapSO3(Jr * delta).
    Eigen::Matrix3d compute_right_jacobian_so3(const Eigen::Vector3d& omega);

} // namespace factorama