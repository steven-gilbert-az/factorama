#include "factorama/imu_preintegrator.hpp"
#include "factorama/random_utils.hpp"
#include <cmath>
#include <stdexcept>

namespace factorama
{

    ImuPreintegrator::ImuPreintegrator(
        const ImuNoiseParams& params,
        const Eigen::Vector3d& accel_bias_init,
        const Eigen::Vector3d& gyro_bias_init)
        : params_(params)
    {
        if (params_.gyro_noise_density <= 0.0 || !std::isfinite(params_.gyro_noise_density)) {
            throw std::invalid_argument("ImuPreintegrator: gyro_noise_density must be positive and finite");
        }
        if (params_.accel_noise_density <= 0.0 || !std::isfinite(params_.accel_noise_density)) {
            throw std::invalid_argument("ImuPreintegrator: accel_noise_density must be positive and finite");
        }
        if (params_.integration_sigma < 0.0 || !std::isfinite(params_.integration_sigma)) {
            throw std::invalid_argument("ImuPreintegrator: integration_sigma must be non-negative and finite");
        }
        reset(accel_bias_init, gyro_bias_init);
    }

    void ImuPreintegrator::reset(const Eigen::Vector3d& accel_bias_init, const Eigen::Vector3d& gyro_bias_init)
    {
        accel_bias_init_ = accel_bias_init;
        gyro_bias_init_ = gyro_bias_init;

        delta_R_.setIdentity();
        delta_v_.setZero();
        delta_p_.setZero();
        total_dt_ = 0.0;
        num_samples_ = 0;

        dR_dbg_.setZero();
        dv_dba_.setZero();
        dv_dbg_.setZero();
        dp_dba_.setZero();
        dp_dbg_.setZero();

        covariance_.setZero();
    }

    void ImuPreintegrator::integrate(const Eigen::Vector3d& accel_B_meas, const Eigen::Vector3d& gyro_B_meas, double dt)
    {
        if (dt <= 0.0 || !std::isfinite(dt)) {
            throw std::invalid_argument("ImuPreintegrator::integrate(): dt must be positive and finite");
        }

        // 1. Remove our initial bias guess from the raw sensor readings
        const Eigen::Vector3d accel = accel_B_meas - accel_bias_init_;
        const Eigen::Vector3d gyro = gyro_B_meas - gyro_bias_init_;

        const Eigen::Vector3d dtheta = gyro * dt;
        const Eigen::Matrix3d step_R = ExpMapSO3(dtheta);
        const Eigen::Matrix3d Jr = compute_right_jacobian_so3(dtheta);
        const Eigen::Matrix3d accel_skew = skew_symmetric(accel);
        const double half_dt2 = 0.5 * dt * dt;

        // 2. Propagate the 9x9 uncertainty: cov_next = A * cov * A^T + B * Q * B^T
        //    State error ordering: [delta_rot (0..2), delta_vel (3..5), delta_pos (6..8)]
        Eigen::Matrix<double, 9, 9> A = Eigen::Matrix<double, 9, 9>::Identity();
        A.block<3, 3>(0, 0) = step_R.transpose();                      // Previous rot error rotated into new body frame
        A.block<3, 3>(3, 0) = -delta_R_ * accel_skew * dt;             // Rot error misdirects accel into velocity
        A.block<3, 3>(6, 0) = -delta_R_ * accel_skew * half_dt2;       // Rot error misdirects accel into position
        A.block<3, 3>(6, 3) = Eigen::Matrix3d::Identity() * dt;        // Velocity error integrates into position

        //    How raw sensor noise [gyro_noise (0..2), accel_noise (3..5)] enters this step
        Eigen::Matrix<double, 9, 6> B = Eigen::Matrix<double, 9, 6>::Zero();
        B.block<3, 3>(0, 0) = -Jr * dt;
        B.block<3, 3>(3, 3) = -delta_R_ * dt;
        B.block<3, 3>(6, 3) = -delta_R_ * half_dt2;

        //    Continuous noise density sigma [unit/sqrt(Hz)] -> discrete sample variance = sigma^2 / dt
        Eigen::Matrix<double, 6, 6> Q = Eigen::Matrix<double, 6, 6>::Zero();
        const double gyro_var = (params_.gyro_noise_density * params_.gyro_noise_density) / dt;
        const double accel_var = (params_.accel_noise_density * params_.accel_noise_density) / dt;
        Q.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * gyro_var;
        Q.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * accel_var;

        covariance_ = A * covariance_ * A.transpose() + B * Q * B.transpose();

        //    Small numerical floor on position so covariance stays strictly invertible even after 1 sample
        if (params_.integration_sigma > 0.0) {
            const double floor_var = params_.integration_sigma * params_.integration_sigma * dt;
            covariance_.block<3, 3>(6, 6).diagonal().array() += floor_var;
        }
        //    Enforce exact symmetry against floating-point rounding
        covariance_ = 0.5 * (covariance_ + covariance_.transpose());

        // 3. Update first-order bias sensitivity matrices (must use delta_R_ BEFORE advancing it)
        dp_dba_ += dv_dba_ * dt - delta_R_ * half_dt2;
        dp_dbg_ += dv_dbg_ * dt - delta_R_ * accel_skew * dR_dbg_ * half_dt2;

        dv_dba_ -= delta_R_ * dt;
        dv_dbg_ -= delta_R_ * accel_skew * dR_dbg_ * dt;

        dR_dbg_ = step_R.transpose() * dR_dbg_ - Jr * dt;

        // 4. Advance nominal relative motion in keyframe i's body frame (standard p += v*dt + 0.5*a*dt^2)
        delta_p_ += delta_v_ * dt + delta_R_ * accel * half_dt2;
        delta_v_ += delta_R_ * accel * dt;
        delta_R_ = delta_R_ * step_R;

        total_dt_ += dt;
        ++num_samples_;
    }

    Eigen::Matrix3d ImuPreintegrator::corrected_delta_R(const Eigen::Vector3d& gyro_bias) const
    {
        const Eigen::Vector3d dbg = gyro_bias - gyro_bias_init_;
        return delta_R_ * ExpMapSO3(dR_dbg_ * dbg);
    }

    Eigen::Vector3d ImuPreintegrator::corrected_delta_v(
        const Eigen::Vector3d& accel_bias, const Eigen::Vector3d& gyro_bias) const
    {
        const Eigen::Vector3d dba = accel_bias - accel_bias_init_;
        const Eigen::Vector3d dbg = gyro_bias - gyro_bias_init_;
        return delta_v_ + dv_dba_ * dba + dv_dbg_ * dbg;
    }

    Eigen::Vector3d ImuPreintegrator::corrected_delta_p(
        const Eigen::Vector3d& accel_bias, const Eigen::Vector3d& gyro_bias) const
    {
        const Eigen::Vector3d dba = accel_bias - accel_bias_init_;
        const Eigen::Vector3d dbg = gyro_bias - gyro_bias_init_;
        return delta_p_ + dp_dba_ * dba + dp_dbg_ * dbg;
    }

    ImuPredictedState ImuPreintegrator::predict(
        const Eigen::Vector3d& pos_i_W,
        const Eigen::Matrix3d& dcm_BW_i,
        const Eigen::Vector3d& vel_i_W,
        const Eigen::Vector3d& accel_bias,
        const Eigen::Vector3d& gyro_bias) const
    {
        // R_WB_i rotates vectors from keyframe i's body frame into World frame
        const Eigen::Matrix3d R_WB_i = dcm_BW_i.transpose();
        const Eigen::Matrix3d dR = corrected_delta_R(gyro_bias);
        const Eigen::Vector3d dv = corrected_delta_v(accel_bias, gyro_bias);
        const Eigen::Vector3d dp = corrected_delta_p(accel_bias, gyro_bias);

        ImuPredictedState out;
        out.pos_W = pos_i_W + vel_i_W * total_dt_ + 0.5 * params_.gravity_W * (total_dt_ * total_dt_) + R_WB_i * dp;
        out.vel_W = vel_i_W + params_.gravity_W * total_dt_ + R_WB_i * dv;
        // R_WB_j = R_WB_i * dR  =>  R_BW_j = dR^T * R_BW_i
        out.dcm_BW = dR.transpose() * dcm_BW_i;
        return out;
    }

    ImuPredictedState ImuPreintegrator::predict(
        const PoseVariable& pose_i,
        const Eigen::Vector3d& vel_i_W,
        const Eigen::Vector3d& accel_bias,
        const Eigen::Vector3d& gyro_bias) const
    {
        return predict(pose_i.pos_W(), pose_i.dcm_CW(), vel_i_W, accel_bias, gyro_bias);
    }

} // namespace factorama
