#pragma once

#include "factorama/base_types.hpp"
#include "factorama/rotation_variable.hpp"
#include "factorama/position_variable.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/generic_variable.hpp"
#include "factorama/numerical_jacobian.hpp"
#include "factorama/random_utils.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace factorama
{
    /**
     * @brief Explicit intent selector for CoordinateTransformFactor
     */
    enum class CoordinateTransformType
    {
        PositionOnly,
        RotationOnly,
        PositionAndRotation
    };

    inline const char *coordinate_transform_type_name(CoordinateTransformType t)
    {
        switch (t) {
            case CoordinateTransformType::PositionOnly:        return "PositionOnly";
            case CoordinateTransformType::RotationOnly:        return "RotationOnly";
            case CoordinateTransformType::PositionAndRotation: return "PositionAndRotation";
        }
        return "Unknown";
    }

    /**
     * @brief Coordinate transformation constraint factor between frames A and B
     *
     * Constrains the relationship between the same entity expressed in two coordinate
     * frames A and B using an explicit CoordinateTransformType:
     *
     * - PositionOnly (3D residual):
     *     p_A ≈ scale_AB * dcm_AB * p_B + B_origin_A
     *     Accepts PositionVariable, PoseVariable (position slice), or 3D GenericVariable.
     *
     * - RotationOnly (3D residual):
     *     dcm_CA ≈ dcm_CB * dcm_AB^T   (equivalently dcm_CA * dcm_AB * dcm_CB^T ≈ I)
     *     Accepts PoseVariable (rotation slice) or RotationVariable.
     *
     * - PositionAndRotation (6D residual: [pos (3); rot (3)]):
     *     Enforces both constraints simultaneously with separate position_sigma and angle_sigma.
     *     Accepts PoseVariable on both ends.
     */
    class CoordinateTransformFactor final : public Factor
    {
    public:
        /**
         * @brief Construct coordinate transform factor (PositionOnly, RotationOnly, or PositionAndRotation)
         * @param id Unique factor identifier
         * @param rot_AB Rotation that transforms a vector from frame B to frame A
         * @param B_origin_A Origin of frame B in frame A (required unless RotationOnly)
         * @param scale_AB Scalar scale from frame B into frame A (required unless RotationOnly)
         * @param var_A Variable expressed in frame A
         * @param var_B Same entity expressed in frame B
         * @param position_sigma Standard deviation of position constraint (or angle_sigma when RotationOnly)
         * @param transform_type Explicit transform mode (defaults to PositionOnly for backwards compatibility)
         * @param angle_sigma Standard deviation of angular constraint in radians (used for RotationOnly / PositionAndRotation)
         */
        CoordinateTransformFactor(int id, RotationVariable *rot_AB, GenericVariable *B_origin_A,
                                  GenericVariable *scale_AB, Variable *var_A, Variable *var_B,
                                  double position_sigma = 1.0,
                                  CoordinateTransformType transform_type = CoordinateTransformType::PositionOnly,
                                  double angle_sigma = -1.0)
            : rot_AB_(rot_AB)
            , B_origin_A_(B_origin_A)
            , scale_AB_(scale_AB)
            , var_A_(var_A)
            , var_B_(var_B)
            , transform_type_(transform_type)
            , position_weight_(1.0)
            , angle_weight_(1.0)
            , size_(transform_type == CoordinateTransformType::PositionAndRotation ? 6 : 3)
        {
            id_ = id;
            validate_and_init(position_sigma, angle_sigma);
        }

        /**
         * @brief Convenience constructor for RotationOnly transforms (no origin or scale variables needed)
         */
        CoordinateTransformFactor(int id, RotationVariable *rot_AB, Variable *var_A, Variable *var_B,
                                  double angle_sigma = 1.0)
            : CoordinateTransformFactor(id, rot_AB, nullptr, nullptr, var_A, var_B, angle_sigma,
                                        CoordinateTransformType::RotationOnly, angle_sigma)
        {
        }

        int residual_size() const override { return size_; }

        CoordinateTransformType transform_type() const { return transform_type_; }

        double weight() const
        {
            return transform_type_ == CoordinateTransformType::RotationOnly ? angle_weight_ : position_weight_;
        }
        double position_weight() const { return position_weight_; }
        double angle_weight() const { return angle_weight_; }

        Eigen::VectorXd compute_residual() const override
        {
            Eigen::VectorXd result(residual_size());
            compute_residual(result);
            return result;
        }

        void compute_residual(Eigen::Ref<Eigen::VectorXd> result) const override
        {
            const Eigen::Matrix3d& dcm_AB = rot_AB_->rotation();

            if (has_position()) {
                const double scale = scale_AB_->value()[0];
                const Eigen::Vector3d pos_A = extract_pos(var_A_);
                const Eigen::Vector3d pos_B = extract_pos(var_B_);
                const Eigen::Vector3d& B_origin_A = B_origin_A_->value();
                const Eigen::Vector3d pos_A_predicted = scale * dcm_AB * pos_B + B_origin_A;
                result.segment<3>(0) = position_weight_ * (pos_A - pos_A_predicted);
            }

            if (has_rotation()) {
                const int rot_row = has_position() ? 3 : 0;
                const Eigen::Matrix3d& R_A = extract_dcm(var_A_);
                const Eigen::Matrix3d& R_B = extract_dcm(var_B_);
                const Eigen::Matrix3d R_err = R_A * dcm_AB * R_B.transpose();
                result.segment<3>(rot_row) = angle_weight_ * LogMapSO3(R_err);
            }
        }

        void compute_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override
        {
            compute_analytical_jacobians(jacobians);
        }

        void compute_numerical_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
        {
            ComputeNumericalJacobians(*const_cast<CoordinateTransformFactor *>(this), jacobians);
        }

        void compute_analytical_jacobians(std::vector<Eigen::MatrixXd>& jacobians_out) const
        {
            const Eigen::Matrix3d& dcm_AB = rot_AB_->rotation();

            if (transform_type_ == CoordinateTransformType::RotationOnly) {
                // variables(): {rot_AB_, var_A_, var_B_}
                ensure_jacobian_count(jacobians_out, 3);
                const Eigen::Matrix3d& R_A = extract_dcm(var_A_);
                const Eigen::Matrix3d& R_B = extract_dcm(var_B_);
                const Eigen::Vector3d e = LogMapSO3(R_A * dcm_AB * R_B.transpose());
                const Eigen::Matrix3d Jl_inv = compute_inverse_left_jacobian_so3(e);
                const Eigen::Matrix3d Jr_inv = Jl_inv.transpose();

                if (rot_AB_->is_constant()) {
                    jacobians_out[0] = Eigen::MatrixXd();
                } else {
                    jacobians_out[0] = angle_weight_ * Jl_inv * R_A;
                }

                if (var_A_->is_constant()) {
                    jacobians_out[1] = Eigen::MatrixXd();
                } else {
                    jacobians_out[1] = Eigen::MatrixXd::Zero(3, var_A_->size());
                    jacobians_out[1].block<3, 3>(0, rot_col_A_) = angle_weight_ * Jl_inv;
                }

                if (var_B_->is_constant()) {
                    jacobians_out[2] = Eigen::MatrixXd();
                } else {
                    jacobians_out[2] = Eigen::MatrixXd::Zero(3, var_B_->size());
                    jacobians_out[2].block<3, 3>(0, rot_col_B_) = -angle_weight_ * Jr_inv;
                }
                return;
            }

            // PositionOnly (3x...) or PositionAndRotation (6x...):
            // variables(): {rot_AB_, B_origin_A_, scale_AB_, var_A_, var_B_}
            ensure_jacobian_count(jacobians_out, 5);
            const double scale = scale_AB_->value()[0];
            const Eigen::Vector3d pos_B = extract_pos(var_B_);
            const Eigen::Vector3d rotated_pos_B = dcm_AB * pos_B;

            Eigen::Matrix3d R_A = Eigen::Matrix3d::Identity();
            Eigen::Matrix3d Jl_inv = Eigen::Matrix3d::Identity();
            Eigen::Matrix3d Jr_inv = Eigen::Matrix3d::Identity();
            if (has_rotation()) {
                R_A = extract_dcm(var_A_);
                const Eigen::Matrix3d& R_B = extract_dcm(var_B_);
                const Eigen::Vector3d e = LogMapSO3(R_A * dcm_AB * R_B.transpose());
                Jl_inv = compute_inverse_left_jacobian_so3(e);
                Jr_inv = Jl_inv.transpose();
            }

            if (rot_AB_->is_constant()) {
                jacobians_out[0] = Eigen::MatrixXd();
            } else {
                jacobians_out[0] = Eigen::MatrixXd::Zero(size_, 3);
                jacobians_out[0].block<3, 3>(0, 0) = position_weight_ * scale * skew_symmetric(rotated_pos_B);
                if (has_rotation()) {
                    jacobians_out[0].block<3, 3>(3, 0) = angle_weight_ * Jl_inv * R_A;
                }
            }

            if (B_origin_A_->is_constant()) {
                jacobians_out[1] = Eigen::MatrixXd();
            } else {
                jacobians_out[1] = Eigen::MatrixXd::Zero(size_, 3);
                jacobians_out[1].block<3, 3>(0, 0) = -position_weight_ * Eigen::Matrix3d::Identity();
            }

            if (scale_AB_->is_constant()) {
                jacobians_out[2] = Eigen::MatrixXd();
            } else {
                jacobians_out[2] = Eigen::MatrixXd::Zero(size_, 1);
                jacobians_out[2].block<3, 1>(0, 0) = -position_weight_ * rotated_pos_B;
            }

            if (var_A_->is_constant()) {
                jacobians_out[3] = Eigen::MatrixXd();
            } else {
                jacobians_out[3] = Eigen::MatrixXd::Zero(size_, var_A_->size());
                jacobians_out[3].block<3, 3>(0, 0) = position_weight_ * Eigen::Matrix3d::Identity();
                if (has_rotation()) {
                    jacobians_out[3].block<3, 3>(3, rot_col_A_) = angle_weight_ * Jl_inv;
                }
            }

            if (var_B_->is_constant()) {
                jacobians_out[4] = Eigen::MatrixXd();
            } else {
                jacobians_out[4] = Eigen::MatrixXd::Zero(size_, var_B_->size());
                jacobians_out[4].block<3, 3>(0, 0) = -position_weight_ * scale * dcm_AB;
                if (has_rotation()) {
                    jacobians_out[4].block<3, 3>(3, rot_col_B_) = -angle_weight_ * Jr_inv;
                }
            }
        }

        std::vector<Variable *> variables() override
        {
            if (transform_type_ == CoordinateTransformType::RotationOnly) {
                return {rot_AB_, var_A_, var_B_};
            }
            return {rot_AB_, B_origin_A_, scale_AB_, var_A_, var_B_};
        }

        FactorType::FactorTypeEnum type() const override { return FactorType::custom; }

        std::string name() const override { return "CoordinateTransformFactor" + std::to_string(id()); }

    private:
        bool has_position() const { return transform_type_ != CoordinateTransformType::RotationOnly; }
        bool has_rotation() const { return transform_type_ != CoordinateTransformType::PositionOnly; }

        static bool is_position_compatible(const Variable *v)
        {
            if (dynamic_cast<const PositionVariable *>(v) != nullptr) return true;
            if (dynamic_cast<const PoseVariable *>(v) != nullptr) return true;
            if (const auto *g = dynamic_cast<const GenericVariable *>(v)) return g->size() == 3;
            return false;
        }

        static int extract_rot_col_offset(const Variable *v)
        {
            if (dynamic_cast<const PoseVariable *>(v) != nullptr) return 3;
            if (dynamic_cast<const RotationVariable *>(v) != nullptr) return 0;
            return -1;
        }

        static Eigen::Vector3d extract_pos(const Variable *v)
        {
            return v->value().head<3>();
        }

        static const Eigen::Matrix3d& extract_dcm(const Variable *v)
        {
            if (const auto *pose = dynamic_cast<const PoseVariable *>(v)) {
                return pose->dcm_CW();
            }
            return static_cast<const RotationVariable *>(v)->rotation();
        }

        void validate_and_init(double position_sigma, double angle_sigma)
        {
            if (rot_AB_ == nullptr) {
                throw std::invalid_argument("CoordinateTransformFactor: rot_AB cannot be nullptr");
            }
            if (var_A_ == nullptr || var_B_ == nullptr) {
                throw std::invalid_argument("CoordinateTransformFactor: var_A and var_B cannot be nullptr");
            }

            if (has_position()) {
                if (B_origin_A_ == nullptr || B_origin_A_->size() != 3) {
                    throw std::invalid_argument("CoordinateTransformFactor: B_origin_A must be a non-null 3D GenericVariable");
                }
                if (scale_AB_ == nullptr || scale_AB_->size() != 1) {
                    throw std::invalid_argument("CoordinateTransformFactor: scale_AB must be a non-null 1D GenericVariable");
                }
                if (!is_position_compatible(var_A_) || !is_position_compatible(var_B_)) {
                    throw std::invalid_argument(
                        "CoordinateTransformFactor (Position): var_A and var_B must be PositionVariable, PoseVariable, or 3D GenericVariable");
                }
                if (!std::isfinite(position_sigma) || position_sigma <= 0.0) {
                    throw std::invalid_argument("CoordinateTransformFactor: position_sigma must be finite and > 0");
                }
                position_weight_ = 1.0 / position_sigma;
            }

            if (has_rotation()) {
                rot_col_A_ = extract_rot_col_offset(var_A_);
                rot_col_B_ = extract_rot_col_offset(var_B_);
                if (rot_col_A_ < 0 || rot_col_B_ < 0) {
                    throw std::invalid_argument(
                        "CoordinateTransformFactor (Rotation): var_A and var_B must be PoseVariable or RotationVariable");
                }
                const double eff_angle_sigma = (angle_sigma > 0.0) ? angle_sigma : position_sigma;
                if (!std::isfinite(eff_angle_sigma) || eff_angle_sigma <= 0.0) {
                    throw std::invalid_argument("CoordinateTransformFactor: angle_sigma must be finite and > 0");
                }
                angle_weight_ = 1.0 / eff_angle_sigma;
            }
        }

        RotationVariable *rot_AB_;
        GenericVariable *B_origin_A_;
        GenericVariable *scale_AB_;
        Variable *var_A_;
        Variable *var_B_;
        CoordinateTransformType transform_type_;
        int rot_col_A_ = -1;
        int rot_col_B_ = -1;
        double position_weight_;
        double angle_weight_;
        int size_;
    };

} // namespace factorama
