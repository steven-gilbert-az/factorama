#include "range_bearing_factor_2d.hpp"
#include "factorama/random_utils.hpp"
#include <cmath>
#include <stdexcept>

namespace factorama
{
    RangeBearingFactor2D::RangeBearingFactor2D(int id, std::shared_ptr<Pose2DVariable> pose_var, std::shared_ptr<Variable> landmark_var,
                                               double range_obs, double bearing_angle_obs, double range_sigma,
                                               double bearing_sigma)
        : pose_var_(pose_var)
        , landmark_var_(landmark_var)
        , range_obs_(range_obs)
        , bearing_angle_obs_(bearing_angle_obs)
    {
        id_ = id;
        assert(pose_var != nullptr && "pose_var cannot be nullptr");
        assert(landmark_var != nullptr && "landmark_var cannot be nullptr");
        assert(landmark_var->size() == 2 && "landmark_var must be 2D");
        assert(range_obs >= 0.0 && "range_obs must be non-negative");
        set_sigmas(Eigen::Vector2d(range_sigma, bearing_sigma));
    }

    void RangeBearingFactor2D::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        Eigen::Vector2d pos_pose = pose_var_->pos_2d();
        Eigen::Vector2d pos_landmark = landmark_var_->value().head<2>();
        Eigen::Vector2d delta_world = pos_landmark - pos_pose;
        Eigen::Matrix2d R_T = pose_var_->dcm_2d().transpose();
        Eigen::Vector2d delta_local = R_T * delta_world;

        double range_pred = delta_local.norm();
        double bearing_pred = std::atan2(delta_local(1), delta_local(0));

        double range_error = range_pred - range_obs_;
        double bearing_error = wrap_angle(bearing_pred - bearing_angle_obs_);

        result.resize(2);
        result(0) = range_error;
        result(1) = bearing_error;
    }

    void RangeBearingFactor2D::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 2);

        Eigen::Vector2d pos_pose = pose_var_->pos_2d();
        double theta = pose_var_->theta();
        double c = std::cos(theta);
        double s = std::sin(theta);

        Eigen::Vector2d pos_landmark = landmark_var_->value().head<2>();
        Eigen::Vector2d delta_world = pos_landmark - pos_pose;
        Eigen::Matrix2d R_T = pose_var_->dcm_2d().transpose();
        Eigen::Vector2d delta_local = R_T * delta_world;

        double dx_local = delta_local(0);
        double dy_local = delta_local(1);
        double r_sq = dx_local * dx_local + dy_local * dy_local;
        double r = std::sqrt(r_sq);

        if (r < MIN_DISTANCE_FROM_POSE) {
            throw std::runtime_error("RangeBearingFactor2D: Landmark too close to pose");
        }

        // --- Jacobian w.r.t. pose [x, y, theta] (2x3) ---
        if (pose_var_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != 3) {
                jacobians[0].resize(size_, 3);
            }
            jacobians[0](0, 0) = -(dx_local * c - dy_local * s) / r;
            jacobians[0](0, 1) = -(dx_local * s + dy_local * c) / r;
            jacobians[0](0, 2) = 0.0;

            jacobians[0](1, 0) = (dy_local * c + dx_local * s) / r_sq;
            jacobians[0](1, 1) = (dy_local * s - dx_local * c) / r_sq;
            jacobians[0](1, 2) = -1.0;
        }

        // --- Jacobian w.r.t. landmark [x, y] (2x2) ---
        if (landmark_var_->is_constant()) {
            jacobians[1] = Eigen::MatrixXd();
        } else {
            if (jacobians[1].rows() != size_ || jacobians[1].cols() != 2) {
                jacobians[1].resize(size_, 2);
            }
            jacobians[1](0, 0) = (dx_local * c - dy_local * s) / r;
            jacobians[1](0, 1) = (dx_local * s + dy_local * c) / r;

            jacobians[1](1, 0) = -(dy_local * c + dx_local * s) / r_sq;
            jacobians[1](1, 1) = -(dy_local * s - dx_local * c) / r_sq;
        }
    }

} // namespace factorama
