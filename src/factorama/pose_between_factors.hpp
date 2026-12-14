#pragma once
#include <cassert>
#include "factorama/base_types.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/random_utils.hpp"
#include "factorama/rotation_variable.hpp"

namespace factorama
{

    /**
     * @brief Position-only relative constraint between pose variables
     *
     * Constrains the position difference between two poses to match a measured difference variable.
     * Only affects the translation components of poses, ignoring rotation.
     *
     * @code
     * auto position_constraint = std::make_shared<PosePositionBetweenFactor>(
     *     factor_id++, pose_a, pose_b, measured_delta_variable, sigma);
     * @endcode
     */
    class PosePositionBetweenFactor final : public Factor
    {
    public:
        PosePositionBetweenFactor(int id, std::shared_ptr<PoseVariable> pose_a, std::shared_ptr<PoseVariable> pose_b, std::shared_ptr<Variable> measured_diff,
                                  double sigma = 1.0, bool local_frame = false)
            : pose_a_(pose_a)
            , pose_b_(pose_b)
            , measured_diff_(measured_diff)
            , local_frame_(local_frame)
            , size_(3)
        {
            id_ = id;
            assert(pose_a != nullptr && "pose_a cannot be nullptr");
            assert(pose_b != nullptr && "pose_b cannot be nullptr");
            assert(measured_diff != nullptr && "measured_diff cannot be nullptr");
            assert(measured_diff_->size() == 3 && "PosePositionBetweenFactor: measured_diff must be 3D");
            set_sigma(sigma);
        }

        int residual_size() const override { return size_; }

        std::vector<std::shared_ptr<Variable>> variables() override { return {pose_a_, pose_b_, measured_diff_}; }

        std::string name() const override
        {
            return "PosePositionBetweenFactor(" + pose_a_->name() + ", " + pose_b_->name() + ", " +
                   measured_diff_->name() + ")";
        }

        FactorType::FactorTypeEnum type() const override { return FactorType::pose_position_between; }

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override
        {
            Eigen::Vector3d diff_W = pose_b_->pos_W() - pose_a_->pos_W();
            if (local_frame_) {
                Eigen::Matrix3d dcm_AW = pose_a_->dcm_CW();
                result = dcm_AW * diff_W - measured_diff_->value();
            } else {
                result = diff_W - measured_diff_->value();
            }
        }

        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override
        {
            ensure_jacobian_count(jacobians, 3);

            if (local_frame_) {
                Eigen::Vector3d diff_W = pose_b_->pos_W() - pose_a_->pos_W();
                Eigen::Matrix3d dcm_AW = pose_a_->dcm_CW();

                if (pose_a_->is_constant()) {
                    jacobians[0] = Eigen::MatrixXd();
                } else {
                    if (jacobians[0].rows() != size_ || jacobians[0].cols() != 6) {
                        jacobians[0].resize(size_, 6);
                    }
                    jacobians[0].setZero();
                    jacobians[0].block<3, 3>(0, 0) = -dcm_AW;
                    Eigen::Vector3d diff_A = dcm_AW * diff_W;
                    jacobians[0].block<3, 3>(0, 3) = -skew_symmetric(diff_A);
                }

                if (pose_b_->is_constant()) {
                    jacobians[1] = Eigen::MatrixXd();
                } else {
                    if (jacobians[1].rows() != size_ || jacobians[1].cols() != 6) {
                        jacobians[1].resize(size_, 6);
                    }
                    jacobians[1].setZero();
                    jacobians[1].block<3, 3>(0, 0) = dcm_AW;
                }
            } else {
                if (pose_a_->is_constant()) {
                    jacobians[0] = Eigen::MatrixXd();
                } else {
                    if (jacobians[0].rows() != size_ || jacobians[0].cols() != 6) {
                        jacobians[0].resize(size_, 6);
                    }
                    jacobians[0].setZero();
                    jacobians[0].block<3, 3>(0, 0).diagonal().array() = -1.0;
                }

                if (pose_b_->is_constant()) {
                    jacobians[1] = Eigen::MatrixXd();
                } else {
                    if (jacobians[1].rows() != size_ || jacobians[1].cols() != 6) {
                        jacobians[1].resize(size_, 6);
                    }
                    jacobians[1].setZero();
                    jacobians[1].block<3, 3>(0, 0).setIdentity();
                }
            }

            if (measured_diff_->is_constant()) {
                jacobians[2] = Eigen::MatrixXd();
            } else {
                if (jacobians[2].rows() != size_ || jacobians[2].cols() != size_) {
                    jacobians[2].resize(size_, size_);
                }
                jacobians[2].setZero();
                jacobians[2].diagonal().array() = -1.0;
            }
        }

    private:
        std::shared_ptr<PoseVariable> pose_a_;
        std::shared_ptr<PoseVariable> pose_b_;
        std::shared_ptr<Variable> measured_diff_;
        bool local_frame_;
        int size_;
    };

    /**
     * @brief Orientation-only relative constraint between pose variables
     *
     * Constrains the rotation difference between two poses to match a calibration rotation variable.
     * Only affects the rotation components of poses, ignoring translation. Commonly used for
     * camera-IMU calibration where relative orientation is known or estimated.
     *
     * @code
     * auto orientation_constraint = std::make_shared<PoseOrientationBetweenFactor>(
     *     factor_id++, pose1, pose2, calibration_rotation, angle_sigma);
     * @endcode
     */
    class PoseOrientationBetweenFactor final : public Factor
    {
    public:
        PoseOrientationBetweenFactor(int id, std::shared_ptr<PoseVariable> pose1, std::shared_ptr<PoseVariable> pose2,
                                     std::shared_ptr<RotationVariable> calibration_rotation_12, double angle_sigma = 1.0)
            : pose1_(pose1)
            , pose2_(pose2)
            , calibration_rotation_12_(calibration_rotation_12)
            , size_(3)
        {
            id_ = id;
            assert(pose1 != nullptr && "pose1 cannot be nullptr");
            assert(pose2 != nullptr && "pose2 cannot be nullptr");
            assert(calibration_rotation_12 != nullptr && "calibration_rotation_12 cannot be nullptr");
            set_sigma(angle_sigma);
        }

        int residual_size() const override { return size_; }

        std::vector<std::shared_ptr<Variable>> variables() override { return {pose1_, pose2_, calibration_rotation_12_}; }

        FactorType::FactorTypeEnum type() const override { return FactorType::pose_orientation_between; }

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override
        {
            Eigen::Matrix3d dcm_P1W = pose1_->dcm_CW();
            Eigen::Matrix3d dcm_P2W = pose2_->dcm_CW();
            Eigen::Matrix3d dcm_P1_P2 = calibration_rotation_12_->rotation();
            Eigen::Matrix3d error = dcm_P2W * dcm_P1W.transpose() * dcm_P1_P2;
            result = LogMapSO3(error);
        }

        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<PoseVariable> pose1_;
        std::shared_ptr<PoseVariable> pose2_;
        std::shared_ptr<RotationVariable> calibration_rotation_12_;
        int size_;
    };

    /**
     * @brief Combined 6-DOF relative pose constraint between two PoseVariables
     *
     * Constrains both translation and rotation between pose_a and pose_b to match measured_between:
     * - Position residual [0..2]:
     *     local_frame=false: (pos_b_W - pos_a_W) - measured_between->pos_W()
     *     local_frame=true:  dcm_AW * (pos_b_W - pos_a_W) - measured_between->pos_W()
     * - Orientation residual [3..5]:
     *     LogMapSO3(dcm_BW * dcm_AW^T * measured_between->dcm_CW())
     */
    class PoseBetweenFactor final : public Factor
    {
    public:
        PoseBetweenFactor(int id, std::shared_ptr<PoseVariable> pose_a, std::shared_ptr<PoseVariable> pose_b, std::shared_ptr<PoseVariable> measured_between,
                          double position_sigma = 1.0, double angle_sigma = 1.0, bool local_frame = false);

        int residual_size() const override { return size_; }

        std::vector<std::shared_ptr<Variable>> variables() override { return {pose_a_, pose_b_, measured_between_}; }

        std::string name() const override
        {
            return "PoseBetweenFactor(" + pose_a_->name() + ", " + pose_b_->name() + ", " +
                   measured_between_->name() + ")";
        }

        FactorType::FactorTypeEnum type() const override { return FactorType::pose_between; }

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<PoseVariable> pose_a_;
        std::shared_ptr<PoseVariable> pose_b_;
        std::shared_ptr<PoseVariable> measured_between_;
        bool local_frame_;
        int size_ = 6;
    };
} // namespace factorama
