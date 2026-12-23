#include "factorama/imu_preintegration_factor.hpp"
#include "factorama/random_utils.hpp"
#include <stdexcept>

namespace factorama
{

    ImuPreintegrationFactor::ImuPreintegrationFactor(
        int id,
        std::shared_ptr<PoseVariable> pose_i,
        std::shared_ptr<Variable> vel_i,
        std::shared_ptr<PoseVariable> pose_j,
        std::shared_ptr<Variable> vel_j,
        std::shared_ptr<Variable> bias_i,
        const ImuPreintegrator& preintegrator)
        : pose_i_(std::move(pose_i))
        , vel_i_(std::move(vel_i))
        , pose_j_(std::move(pose_j))
        , vel_j_(std::move(vel_j))
        , bias_i_(std::move(bias_i))
        , preint_(preintegrator)
    {
        id_ = id;
        if (!pose_i_ || !vel_i_ || !pose_j_ || !vel_j_ || !bias_i_) {
            throw std::invalid_argument("ImuPreintegrationFactor: variables cannot be nullptr");
        }
        if (pose_i_ == pose_j_ || vel_i_ == vel_j_) {
            throw std::invalid_argument("ImuPreintegrationFactor: keyframe i and j poses/velocities must be distinct");
        }
        if (vel_i_->size() != 3 || vel_j_->size() != 3) {
            throw std::invalid_argument("ImuPreintegrationFactor: vel_i and vel_j must be 3D variables");
        }
        if (bias_i_->size() != 6) {
            throw std::invalid_argument(
                "ImuPreintegrationFactor: bias_i must be a 6D variable [accel_bias(0..2), gyro_bias(3..5)]");
        }
        if (preint_.num_samples() <= 0 || preint_.total_dt() <= 0.0) {
            throw std::invalid_argument("ImuPreintegrationFactor: preintegrator must contain at least one IMU sample");
        }

        // Let the base Factor class handle Cholesky whitening of the correlated 9x9 covariance
        set_covariance(preint_.covariance());
    }

    void ImuPreintegrationFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        const Eigen::Vector3d p_i = pose_i_->pos_W();
        const Eigen::Matrix3d R_i = pose_i_->dcm_CW(); // World -> Body i
        const Eigen::Vector3d v_i = vel_i_->value();

        const Eigen::Vector3d p_j = pose_j_->pos_W();
        const Eigen::Matrix3d R_j = pose_j_->dcm_CW(); // World -> Body j
        const Eigen::Vector3d v_j = vel_j_->value();

        const Eigen::Vector3d ba = bias_i_->value().segment<3>(0);
        const Eigen::Vector3d bg = bias_i_->value().segment<3>(3);

        const double dt = preint_.total_dt();
        const Eigen::Vector3d& g = preint_.params().gravity_W;

        // First-order bias-corrected preintegrated measurements in Body i frame
        const Eigen::Matrix3d dR = preint_.corrected_delta_R(bg);
        const Eigen::Vector3d dv = preint_.corrected_delta_v(ba, bg);
        const Eigen::Vector3d dp = preint_.corrected_delta_p(ba, bg);

        // 1. Rotation error: compare relative rotation (R_i * R_j^T) against measured dR
        const Eigen::Matrix3d R_err = dR.transpose() * R_i * R_j.transpose();
        result.segment<3>(0) = LogMapSO3(R_err);

        // 2. Velocity error (expressed in Body i frame)
        result.segment<3>(3) = R_i * (v_j - v_i - g * dt) - dv;

        // 3. Position error (expressed in Body i frame)
        result.segment<3>(6) = R_i * (p_j - p_i - v_i * dt - 0.5 * g * (dt * dt)) - dp;
    }

    void ImuPreintegrationFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 5);

        const Eigen::Vector3d p_i = pose_i_->pos_W();
        const Eigen::Matrix3d R_i = pose_i_->dcm_CW();
        const Eigen::Vector3d v_i = vel_i_->value();

        const Eigen::Vector3d p_j = pose_j_->pos_W();
        const Eigen::Matrix3d R_j = pose_j_->dcm_CW();
        const Eigen::Vector3d v_j = vel_j_->value();

        const Eigen::Vector3d bg = bias_i_->value().segment<3>(3);
        const Eigen::Vector3d dbg = bg - preint_.gyro_bias_init();

        const double dt = preint_.total_dt();
        const Eigen::Vector3d& g = preint_.params().gravity_W;

        const Eigen::Matrix3d dR = preint_.corrected_delta_R(bg);
        const Eigen::Matrix3d R_err = dR.transpose() * R_i * R_j.transpose();
        const Eigen::Vector3d r_rot = LogMapSO3(R_err);

        // Jl_inv(r_rot) maps a small left-multiplied rotation error into a change in r_rot;
        // Jr_inv(r_rot) = Jl_inv(-r_rot) maps a small right-multiplied rotation error into a change in r_rot.
        const Eigen::Matrix3d Jl_inv = compute_inverse_left_jacobian_so3(r_rot);
        const Eigen::Matrix3d Jr_inv = compute_inverse_left_jacobian_so3(-r_rot);

        // World-frame velocity & position deltas rotated into Body i frame
        const Eigen::Vector3d u_v = R_i * (v_j - v_i - g * dt);
        const Eigen::Vector3d u_p = R_i * (p_j - p_i - v_i * dt - 0.5 * g * (dt * dt));

        auto prepare = [&](size_t idx, int cols) -> Eigen::MatrixXd& {
            if (jacobians[idx].rows() != 9 || jacobians[idx].cols() != cols) {
                jacobians[idx].resize(9, cols);
            }
            jacobians[idx].setZero();
            return jacobians[idx];
        };

        // 0. d(residual) / d(pose_i)  [columns 0..2 = position, columns 3..5 = left rotation perturbation]
        if (pose_i_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            auto& J = prepare(0, 6);
            // Rotation residual depends only on pose_i's rotation
            J.block<3, 3>(0, 3) = Jl_inv * dR.transpose();
            // Velocity residual depends on pose_i's rotation: d(Exp(dtheta)*R_i*v)/d(dtheta) = -[R_i*v]_x
            J.block<3, 3>(3, 3) = -skew_symmetric(u_v);
            // Position residual depends on pose_i's position and rotation
            J.block<3, 3>(6, 0) = -R_i;
            J.block<3, 3>(6, 3) = -skew_symmetric(u_p);
        }

        // 1. d(residual) / d(vel_i)  [9x3]
        if (vel_i_->is_constant()) {
            jacobians[1] = Eigen::MatrixXd();
        } else {
            auto& J = prepare(1, 3);
            J.block<3, 3>(3, 0) = -R_i;
            J.block<3, 3>(6, 0) = -R_i * dt;
        }

        // 2. d(residual) / d(pose_j)  [columns 0..2 = position, columns 3..5 = left rotation perturbation]
        if (pose_j_->is_constant()) {
            jacobians[2] = Eigen::MatrixXd();
        } else {
            auto& J = prepare(2, 6);
            J.block<3, 3>(0, 3) = -Jr_inv;
            J.block<3, 3>(6, 0) = R_i;
        }

        // 3. d(residual) / d(vel_j)  [9x3]
        if (vel_j_->is_constant()) {
            jacobians[3] = Eigen::MatrixXd();
        } else {
            auto& J = prepare(3, 3);
            J.block<3, 3>(3, 0) = R_i;
        }

        // 4. d(residual) / d(bias_i)  [columns 0..2 = accel_bias, columns 3..5 = gyro_bias]
        if (bias_i_->is_constant()) {
            jacobians[4] = Eigen::MatrixXd();
        } else {
            auto& J = prepare(4, 6);
            const Eigen::Matrix3d Jr_bias = compute_right_jacobian_so3(preint_.dR_dbg() * dbg);
            J.block<3, 3>(0, 3) = -Jl_inv * Jr_bias * preint_.dR_dbg();
            J.block<3, 3>(3, 0) = -preint_.dv_dba();
            J.block<3, 3>(3, 3) = -preint_.dv_dbg();
            J.block<3, 3>(6, 0) = -preint_.dp_dba();
            J.block<3, 3>(6, 3) = -preint_.dp_dbg();
        }
    }

    std::vector<std::shared_ptr<Variable>> ImuPreintegrationFactor::variables()
    {
        return {pose_i_, vel_i_, pose_j_, vel_j_, bias_i_};
    }

    std::string ImuPreintegrationFactor::name() const
    {
        return "ImuPreintegrationFactor(" + pose_i_->name() + " -> " + pose_j_->name() + ")";
    }

} // namespace factorama
