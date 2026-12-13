#include "factorama/bearing_projection_factor_2d.hpp"

namespace factorama
{
    void BearingProjectionFactor2D::compute_tangent_basis()
    {
        Eigen::Vector3d k_abs = bearing_C_observed_.cwiseAbs();
        Eigen::Vector3d u1;

        if (k_abs.x() <= k_abs.y() && k_abs.x() <= k_abs.z()) {
            u1 = Eigen::Vector3d::UnitX();
        } else if (k_abs.y() <= k_abs.z()) {
            u1 = Eigen::Vector3d::UnitY();
        } else {
            u1 = Eigen::Vector3d::UnitZ();
        }

        Eigen::Vector3d t1 = u1 - bearing_C_observed_.dot(u1) * bearing_C_observed_;
        t1.normalize();
        Eigen::Vector3d t2 = bearing_C_observed_.cross(t1);

        T_.col(0) = t1;
        T_.col(1) = t2;
    }

    void BearingProjectionFactor2D::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        Eigen::Vector3d pos_W = landmark_->pos_W();
        Eigen::Vector3d pos_W_cam = pose_->pos_W();
        Eigen::Matrix3d dcm_CW = pose_->dcm_CW();

        Eigen::Vector3d bearing_C = (dcm_CW * (pos_W - pos_W_cam)).normalized();
        double depth = bearing_C_observed_.dot(bearing_C);

        if (depth <= reverse_depth_tolerance_) {
            result.resize(2);
            result = Eigen::Vector2d::Constant(1.0);
            return;
        }

        result.resize(2);
        result = T_.transpose() * bearing_C;
    }

    void BearingProjectionFactor2D::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 2);

        Eigen::Vector3d pos_W = landmark_->pos_W();
        Eigen::Vector3d pos_W_cam = pose_->pos_W();
        Eigen::Matrix3d dcm_CW = pose_->dcm_CW();

        Eigen::Vector3d pos_C = dcm_CW * (pos_W - pos_W_cam);
        double pos_C_norm = pos_C.norm();

        Eigen::Vector3d bearing_C = Eigen::Vector3d::Zero();
        double depth = 0.0;
        if (pos_C_norm >= 1e-12) {
            bearing_C = pos_C / pos_C_norm;
            depth = bearing_C_observed_.dot(bearing_C);
        }

        if (pos_C_norm < 1e-12 || depth <= reverse_depth_tolerance_) {
            if (pose_->is_constant()) {
                jacobians[0] = Eigen::MatrixXd();
            } else {
                if (jacobians[0].rows() != size_ || jacobians[0].cols() != 6) {
                    jacobians[0].resize(size_, 6);
                }
                jacobians[0].setZero();
            }

            if (landmark_->is_constant()) {
                jacobians[1] = Eigen::MatrixXd();
            } else {
                if (jacobians[1].rows() != size_ || jacobians[1].cols() != 3) {
                    jacobians[1].resize(size_, 3);
                }
                jacobians[1].setZero();
            }
            return;
        }

        Eigen::Matrix3d d_bearing_d_pos =
            (Eigen::Matrix3d::Identity() - bearing_C * bearing_C.transpose()) / pos_C_norm;

        Eigen::Matrix<double, 2, 3> J_y = T_.transpose();

        if (pose_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != 6) {
                jacobians[0].resize(size_, 6);
            }
            Eigen::Matrix<double, 3, 6> dy_dpose;
            dy_dpose.block<3, 3>(0, 0) = -d_bearing_d_pos * dcm_CW;
            Eigen::Matrix3d skew = -skew_symmetric(pos_C);
            dy_dpose.block<3, 3>(0, 3) = d_bearing_d_pos * skew;

            jacobians[0] = J_y * dy_dpose;
        }

        if (landmark_->is_constant()) {
            jacobians[1] = Eigen::MatrixXd();
        } else {
            if (jacobians[1].rows() != size_ || jacobians[1].cols() != 3) {
                jacobians[1].resize(size_, 3);
            }
            Eigen::Matrix3d dy_dlandmark = d_bearing_d_pos * dcm_CW;
            jacobians[1] = J_y * dy_dlandmark;
        }
    }
} // namespace factorama
