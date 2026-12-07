#include "factorama/orientation_between_factor.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/random_utils.hpp"
#include "factorama/rotation_variable.hpp"
#include <cmath>
#include <stdexcept>

namespace factorama
{

    namespace
    {
        const Eigen::Matrix3d& extract_dcm(const Variable *var)
        {
            if (const auto *pose = dynamic_cast<const PoseVariable *>(var)) {
                return pose->dcm_CW();
            }
            if (const auto *rot = dynamic_cast<const RotationVariable *>(var)) {
                return rot->dcm_AB();
            }
            throw std::invalid_argument(
                "OrientationBetweenFactor: variables must be PoseVariable or RotationVariable");
        }

        int extract_rot_col_offset(const Variable *var)
        {
            if (dynamic_cast<const PoseVariable *>(var) != nullptr) {
                return 3;
            }
            if (dynamic_cast<const RotationVariable *>(var) != nullptr) {
                return 0;
            }
            throw std::invalid_argument(
                "OrientationBetweenFactor: variables must be PoseVariable or RotationVariable");
        }
    } // namespace

    OrientationBetweenFactor::OrientationBetweenFactor(int id, Variable *var_1, Variable *var_2,
                                                       const Eigen::Matrix3d& dcm_21_expected,
                                                       double angle_sigma)
        : var_1_(var_1)
        , var_2_(var_2)
        , rot_col_1_(0)
        , rot_col_2_(0)
        , dcm_21_expected_T_(dcm_21_expected.transpose())
        , weight_(1.0 / angle_sigma)
    {
        id_ = id;
        if (var_1_ == nullptr || var_2_ == nullptr) {
            throw std::invalid_argument("OrientationBetweenFactor: variables cannot be nullptr");
        }
        if (var_1_ == var_2_) {
            throw std::invalid_argument("OrientationBetweenFactor: var_1 and var_2 must be distinct");
        }
        rot_col_1_ = extract_rot_col_offset(var_1_);
        rot_col_2_ = extract_rot_col_offset(var_2_);
        if (!dcm_21_expected.allFinite()) {
            throw std::invalid_argument("OrientationBetweenFactor: dcm_21_expected must be finite");
        }
        if (!std::isfinite(angle_sigma) || angle_sigma <= 0.0) {
            throw std::invalid_argument("OrientationBetweenFactor: angle_sigma must be finite and greater than zero");
        }
    }

    Eigen::VectorXd OrientationBetweenFactor::compute_residual() const
    {
        Eigen::VectorXd result(3);
        compute_residual(result);
        return result;
    }

    void OrientationBetweenFactor::compute_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        const Eigen::Matrix3d& R1 = extract_dcm(var_1_);
        const Eigen::Matrix3d& R2 = extract_dcm(var_2_);
        const Eigen::Matrix3d error = dcm_21_expected_T_ * R2 * R1.transpose();
        result = weight_ * LogMapSO3(error);
    }

    void OrientationBetweenFactor::compute_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 2);

        const Eigen::Matrix3d& R1 = extract_dcm(var_1_);
        const Eigen::Matrix3d& R2 = extract_dcm(var_2_);
        const Eigen::Matrix3d error = dcm_21_expected_T_ * R2 * R1.transpose();
        const Eigen::Vector3d residual_vec = LogMapSO3(error);

        const Eigen::Matrix3d Jl_inv = compute_inverse_left_jacobian_so3(residual_vec);
        const Eigen::Matrix3d Jr_inv = Jl_inv.transpose();

        if (var_1_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != 3 || jacobians[0].cols() != var_1_->size()) {
                jacobians[0].resize(3, var_1_->size());
            }
            jacobians[0].setZero();
            jacobians[0].block<3, 3>(0, rot_col_1_) = -weight_ * Jr_inv;
        }

        if (var_2_->is_constant()) {
            jacobians[1] = Eigen::MatrixXd();
        } else {
            if (jacobians[1].rows() != 3 || jacobians[1].cols() != var_2_->size()) {
                jacobians[1].resize(3, var_2_->size());
            }
            jacobians[1].setZero();
            jacobians[1].block<3, 3>(0, rot_col_2_) = weight_ * Jl_inv * dcm_21_expected_T_;
        }
    }

    std::vector<Variable *> OrientationBetweenFactor::variables()
    {
        return {var_1_, var_2_};
    }

    std::string OrientationBetweenFactor::name() const
    {
        return "OrientationBetweenFactor(" + var_1_->name() + ", " + var_2_->name() + ")";
    }

} // namespace factorama
