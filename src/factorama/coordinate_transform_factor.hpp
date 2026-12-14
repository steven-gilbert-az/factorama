#pragma once

#include "factorama/base_types.hpp"
#include "factorama/similarity_transform_variable.hpp"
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
     *     p_A ≈ scale * dcm_AB * p_B + translation
     *     Uses a SimilarityTransformVariable; accepts PositionVariable, PoseVariable, or 3D GenericVariable.
     *
     * - RotationOnly (3D residual):
     *     dcm_CA ≈ dcm_CB * dcm_AB^T   (equivalently dcm_CA * dcm_AB * dcm_CB^T ≈ I)
     *     Accepts either RotationVariable or SimilarityTransformVariable for the frame transform,
     *     and PoseVariable or RotationVariable for var_A / var_B.
     *
     * - PositionAndRotation (6D residual: [pos (3); rot (3)]):
     *     Enforces both constraints simultaneously with separate position_sigma and angle_sigma.
     *     Uses SimilarityTransformVariable and PoseVariable on both ends.
     */
    class CoordinateTransformFactor final : public Factor
    {
    public:
        /**
         * @brief Construct coordinate transform factor with a 7-DOF SimilarityTransformVariable
         */
        CoordinateTransformFactor(int id, std::shared_ptr<SimilarityTransformVariable> transform_AB,
                                  std::shared_ptr<Variable> var_A, std::shared_ptr<Variable> var_B,
                                  double position_sigma = 1.0,
                                  CoordinateTransformType transform_type = CoordinateTransformType::PositionOnly,
                                  double angle_sigma = -1.0)
            : transform_AB_(transform_AB)
            , rot_AB_(nullptr)
            , var_A_(var_A)
            , var_B_(var_B)
            , transform_type_(transform_type)
            , size_(transform_type == CoordinateTransformType::PositionAndRotation ? 6 : 3)
        {
            id_ = id;
            validate_and_init(position_sigma, angle_sigma);
        }

        /**
         * @brief Convenience constructor for RotationOnly transforms using a 3-DOF RotationVariable
         */
        CoordinateTransformFactor(int id, std::shared_ptr<RotationVariable> rot_AB, std::shared_ptr<Variable> var_A, std::shared_ptr<Variable> var_B,
                                  double angle_sigma = 1.0)
            : transform_AB_(nullptr)
            , rot_AB_(rot_AB)
            , var_A_(var_A)
            , var_B_(var_B)
            , transform_type_(CoordinateTransformType::RotationOnly)
            , size_(3)
        {
            id_ = id;
            validate_and_init(angle_sigma, angle_sigma);
        }

        int residual_size() const override { return size_; }

        CoordinateTransformType transform_type() const { return transform_type_; }

        void compute_numerical_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
        {
            ComputeNumericalJacobians(*const_cast<CoordinateTransformFactor *>(this), jacobians);
        }

        void compute_analytical_jacobians(std::vector<Eigen::MatrixXd>& jacobians_out) const
        {
            compute_jacobians(jacobians_out);
        }

        std::vector<std::shared_ptr<Variable>> variables() override
        {
            std::shared_ptr<Variable> xform_var = transform_AB_
                ? std::static_pointer_cast<Variable>(transform_AB_)
                : std::static_pointer_cast<Variable>(rot_AB_);
            return {xform_var, var_A_, var_B_};
        }

        FactorType::FactorTypeEnum type() const override { return FactorType::coordinate_transform; }

        std::string name() const override { return "CoordinateTransformFactor" + std::to_string(id()); }

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override
        {
            const Eigen::Matrix3d& dcm_AB = transform_dcm();

            if (has_position()) {
                const Eigen::Vector3d pos_A = extract_pos(var_A_.get());
                const Eigen::Vector3d pos_B = extract_pos(var_B_.get());
                result.segment<3>(0) = pos_A - transform_AB_->apply(pos_B);
            }

            if (has_rotation()) {
                const int rot_row = has_position() ? 3 : 0;
                const Eigen::Matrix3d& R_A = extract_dcm(var_A_.get());
                const Eigen::Matrix3d& R_B = extract_dcm(var_B_.get());
                result.segment<3>(rot_row) = LogMapSO3(R_A * dcm_AB * R_B.transpose());
            }
        }

        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians_out) const override
        {
            ensure_jacobian_count(jacobians_out, 3);

            const Eigen::Matrix3d& dcm_AB = transform_dcm();
            const Variable *xform_var = transform_AB_ ? static_cast<const Variable *>(transform_AB_.get())
                                                      : static_cast<const Variable *>(rot_AB_.get());
            const int xform_rot_col = transform_AB_ ? 3 : 0;

            double scale = 1.0;
            Eigen::Vector3d rotated_pos_B = Eigen::Vector3d::Zero();
            if (has_position()) {
                scale = transform_AB_->scale();
                rotated_pos_B = dcm_AB * extract_pos(var_B_.get());
            }

            Eigen::Matrix3d R_A = Eigen::Matrix3d::Identity();
            Eigen::Matrix3d Jl_inv = Eigen::Matrix3d::Identity();
            Eigen::Matrix3d Jr_inv = Eigen::Matrix3d::Identity();
            if (has_rotation()) {
                R_A = extract_dcm(var_A_.get());
                const Eigen::Matrix3d& R_B = extract_dcm(var_B_.get());
                const Eigen::Vector3d e = LogMapSO3(R_A * dcm_AB * R_B.transpose());
                Jl_inv = compute_inverse_left_jacobian_so3(e);
                Jr_inv = Jl_inv.transpose();
            }

            const int rot_row = has_position() ? 3 : 0;

            // Jacobian w.r.t. transform variable (SimilarityTransformVariable 7D or RotationVariable 3D)
            if (xform_var->is_constant()) {
                jacobians_out[0] = Eigen::MatrixXd();
            } else {
                jacobians_out[0] = Eigen::MatrixXd::Zero(size_, xform_var->size());
                if (has_position()) {
                    jacobians_out[0].block<3, 3>(0, 0) = -Eigen::Matrix3d::Identity();
                    jacobians_out[0].block<3, 3>(0, 3) = scale * skew_symmetric(rotated_pos_B);
                    jacobians_out[0].block<3, 1>(0, 6) = -scale * rotated_pos_B;
                }
                if (has_rotation()) {
                    jacobians_out[0].block<3, 3>(rot_row, xform_rot_col) = Jl_inv * R_A;
                }
            }

            // Jacobian w.r.t. var_A
            if (var_A_->is_constant()) {
                jacobians_out[1] = Eigen::MatrixXd();
            } else {
                jacobians_out[1] = Eigen::MatrixXd::Zero(size_, var_A_->size());
                if (has_position()) {
                    jacobians_out[1].block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
                }
                if (has_rotation()) {
                    jacobians_out[1].block<3, 3>(rot_row, rot_col_A_) = Jl_inv;
                }
            }

            // Jacobian w.r.t. var_B
            if (var_B_->is_constant()) {
                jacobians_out[2] = Eigen::MatrixXd();
            } else {
                jacobians_out[2] = Eigen::MatrixXd::Zero(size_, var_B_->size());
                if (has_position()) {
                    jacobians_out[2].block<3, 3>(0, 0) = -scale * dcm_AB;
                }
                if (has_rotation()) {
                    jacobians_out[2].block<3, 3>(rot_row, rot_col_B_) = -Jr_inv;
                }
            }
        }

    private:
        bool has_position() const { return transform_type_ != CoordinateTransformType::RotationOnly; }
        bool has_rotation() const { return transform_type_ != CoordinateTransformType::PositionOnly; }

        const Eigen::Matrix3d& transform_dcm() const
        {
            return transform_AB_ ? transform_AB_->dcm_AB() : rot_AB_->rotation();
        }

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
            if (transform_AB_ == nullptr && rot_AB_ == nullptr) {
                throw std::invalid_argument("CoordinateTransformFactor: transform variable cannot be nullptr");
            }
            if (var_A_ == nullptr || var_B_ == nullptr) {
                throw std::invalid_argument("CoordinateTransformFactor: var_A and var_B cannot be nullptr");
            }

            if (has_position()) {
                if (transform_AB_ == nullptr) {
                    throw std::invalid_argument(
                        "CoordinateTransformFactor (Position): requires SimilarityTransformVariable");
                }
                if (!is_position_compatible(var_A_.get()) || !is_position_compatible(var_B_.get())) {
                    throw std::invalid_argument(
                        "CoordinateTransformFactor (Position): var_A and var_B must be PositionVariable, PoseVariable, or 3D GenericVariable");
                }
                if (!std::isfinite(position_sigma) || position_sigma <= 0.0) {
                    throw std::invalid_argument("CoordinateTransformFactor: position_sigma must be finite and > 0");
                }
            }

            if (has_rotation()) {
                rot_col_A_ = extract_rot_col_offset(var_A_.get());
                rot_col_B_ = extract_rot_col_offset(var_B_.get());
                if (rot_col_A_ < 0 || rot_col_B_ < 0) {
                    throw std::invalid_argument(
                        "CoordinateTransformFactor (Rotation): var_A and var_B must be PoseVariable or RotationVariable");
                }
                const double eff_angle_sigma = (angle_sigma > 0.0) ? angle_sigma : position_sigma;
                if (!std::isfinite(eff_angle_sigma) || eff_angle_sigma <= 0.0) {
                    throw std::invalid_argument("CoordinateTransformFactor: angle_sigma must be finite and > 0");
                }
                if (has_position()) {
                    Eigen::Matrix<double, 6, 1> sigmas;
                    sigmas << position_sigma, position_sigma, position_sigma,
                              eff_angle_sigma, eff_angle_sigma, eff_angle_sigma;
                    set_sigmas(sigmas);
                } else {
                    set_sigma(eff_angle_sigma);
                }
            } else {
                set_sigma(position_sigma);
            }
        }

        std::shared_ptr<SimilarityTransformVariable> transform_AB_;
        std::shared_ptr<RotationVariable> rot_AB_;
        std::shared_ptr<Variable> var_A_;
        std::shared_ptr<Variable> var_B_;
        CoordinateTransformType transform_type_;
        int rot_col_A_ = -1;
        int rot_col_B_ = -1;
        int size_;
    };

} // namespace factorama
