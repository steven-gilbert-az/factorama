#include "pose_2d_between_factor.hpp"
#include "factorama/random_utils.hpp"
#include <cmath>

namespace factorama
{
    Pose2DBetweenFactor::Pose2DBetweenFactor(int id, std::shared_ptr<Pose2DVariable> pose_a, std::shared_ptr<Pose2DVariable> pose_b,
                                             std::shared_ptr<Variable> measured_between_variable, double position_sigma,
                                             double angle_sigma, bool local_frame)
        : pose_a_(pose_a)
        , pose_b_(pose_b)
        , measured_between_variable_(measured_between_variable)
        , local_frame_(local_frame)
    {
        id_ = id;
        assert(pose_a != nullptr && "pose_a cannot be nullptr");
        assert(pose_b != nullptr && "pose_b cannot be nullptr");
        assert(measured_between_variable != nullptr && "measured_between_variable cannot be nullptr");
        assert(measured_between_variable->size() == 3 &&
               "measured_between_variable must be 3-dimensional [dx, dy, dtheta]");
        set_sigmas(Eigen::Vector3d(position_sigma, position_sigma, angle_sigma));
    }

    void Pose2DBetweenFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        result.resize(3);

        Eigen::Vector2d relative_pos_W = pose_b_->pos_2d() - pose_a_->pos_2d();
        Eigen::Vector2d measured_pos = measured_between_variable_->value().head<2>();
        if (local_frame_) {
            Eigen::Matrix2d dcm_AW = pose_a_->dcm_2d().transpose();
            result.head<2>() = dcm_AW * relative_pos_W - measured_pos;
        } else {
            result.head<2>() = relative_pos_W - measured_pos;
        }

        double relative_angle = pose_b_->theta() - pose_a_->theta();
        double measured_angle = measured_between_variable_->value()(2);
        result(2) = wrap_angle(relative_angle - measured_angle);
    }

    void Pose2DBetweenFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 3);

        if (local_frame_) {
            Eigen::Vector2d relative_pos_W = pose_b_->pos_2d() - pose_a_->pos_2d();
            Eigen::Matrix2d dcm_AW = pose_a_->dcm_2d().transpose();

            if (pose_a_->is_constant()) {
                jacobians[0] = Eigen::MatrixXd();
            } else {
                if (jacobians[0].rows() != size_ || jacobians[0].cols() != size_) {
                    jacobians[0].resize(size_, size_);
                }
                jacobians[0].setZero();
                jacobians[0].block<2, 2>(0, 0) = -dcm_AW;
                Eigen::Matrix2d J_perp;
                J_perp << 0, -1, 1, 0;
                jacobians[0].block<2, 1>(0, 2) = -J_perp * dcm_AW * relative_pos_W;
                jacobians[0](2, 2) = -1.0;
            }

            if (pose_b_->is_constant()) {
                jacobians[1] = Eigen::MatrixXd();
            } else {
                if (jacobians[1].rows() != size_ || jacobians[1].cols() != size_) {
                    jacobians[1].resize(size_, size_);
                }
                jacobians[1].setZero();
                jacobians[1].block<2, 2>(0, 0) = dcm_AW;
                jacobians[1](2, 2) = 1.0;
            }
        } else {
            if (pose_a_->is_constant()) {
                jacobians[0] = Eigen::MatrixXd();
            } else {
                if (jacobians[0].rows() != size_ || jacobians[0].cols() != size_) {
                    jacobians[0].resize(size_, size_);
                }
                jacobians[0].setZero();
                jacobians[0].diagonal().array() = -1.0;
            }

            if (pose_b_->is_constant()) {
                jacobians[1] = Eigen::MatrixXd();
            } else {
                if (jacobians[1].rows() != size_ || jacobians[1].cols() != size_) {
                    jacobians[1].resize(size_, size_);
                }
                jacobians[1].setIdentity();
            }
        }

        if (measured_between_variable_->is_constant()) {
            jacobians[2] = Eigen::MatrixXd();
        } else {
            if (jacobians[2].rows() != size_ || jacobians[2].cols() != size_) {
                jacobians[2].resize(size_, size_);
            }
            jacobians[2].setZero();
            jacobians[2].diagonal().array() = -1.0;
        }
    }

} // namespace factorama
