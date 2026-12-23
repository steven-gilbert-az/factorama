#pragma once

#include <Eigen/Dense>
#include "factorama/pose_variable.hpp"

namespace factorama
{

    /**
     * @brief Physical sensor noise settings and gravity vector for IMU preintegration.
     *
     * Noise densities are continuous-time datasheet values (the standard units printed on
     * IMU datasheets):
     *   - gyro_noise_density:  rad / s / sqrt(Hz)
     *   - accel_noise_density: m / s^2 / sqrt(Hz)
     *
     * Gravity defaults to NED (+Z down = +9.81 m/s^2). For ENU (+Z up), set
     * gravity_W = Eigen::Vector3d(0.0, 0.0, -9.81).
     */
    struct ImuNoiseParams
    {
        double gyro_noise_density = 1e-3;                             ///< Gyroscope white noise [rad/s/sqrt(Hz)]
        double accel_noise_density = 1e-2;                            ///< Accelerometer white noise [m/s^2/sqrt(Hz)]
        double integration_sigma = 1e-4;                              ///< Small position floor [m/sqrt(s)] so 9x9 cov stays invertible on 1-2 samples
        Eigen::Vector3d gravity_W = Eigen::Vector3d(0.0, 0.0, 9.81);  ///< Gravity vector in World frame (default NED: +Z down)
    };

    /**
     * @brief Dead-reckoned World-frame state produced by ImuPreintegrator::predict().
     */
    struct ImuPredictedState
    {
        Eigen::Vector3d pos_W = Eigen::Vector3d::Zero();      ///< Predicted body position in World frame [m]
        Eigen::Matrix3d dcm_BW = Eigen::Matrix3d::Identity(); ///< Predicted World-to-Body rotation (matches PoseVariable::dcm_CW)
        Eigen::Vector3d vel_W = Eigen::Vector3d::Zero();      ///< Predicted body velocity in World frame [m/s]
    };

    /**
     * @brief Accumulates high-rate IMU samples between two keyframes into a single relative measurement.
     *
     * Why preintegrate?
     *   An IMU produces hundreds of samples per second, while keyframes are created much more slowly.
     *   Instead of integrating accelerometer and gyro readings in the World frame (which would require
     *   re-integrating every time the optimizer updates keyframe i's orientation or velocity), this class
     *   integrates purely in keyframe i's starting body frame (without gravity):
     *     - delta_R: rotation from body frame j into body frame i (R_Bi_Bj)
     *     - delta_v: velocity change in body frame i (excluding gravity)
     *     - delta_p: displacement in body frame i (excluding gravity and v_i * dt)
     *
     *   It also tracks:
     *     - Five 3x3 bias sensitivity matrices so the optimizer can adjust IMU bias with a cheap linear
     *       update rather than re-integrating all raw samples.
     *     - A correlated 9x9 uncertainty matrix (ordering: [rotation(0..2), velocity(3..5), position(6..8)])
     *       passed straight to ImuPreintegrationFactor via Factor::set_covariance().
     *
     * Sign convention for accelerometer readings (standard IMU specific force):
     *   An IMU sitting stationary on a flat table measures specific force a_meas = R_BW * (a_W - g_W) + b_a.
     *   In NED (g_W = [0, 0, +9.81]), a stationary upright IMU reads a_meas = [0, 0, -9.81] m/s^2.
     */
    class ImuPreintegrator
    {
    public:
        explicit ImuPreintegrator(
            const ImuNoiseParams& params = ImuNoiseParams{},
            const Eigen::Vector3d& accel_bias_init = Eigen::Vector3d::Zero(),
            const Eigen::Vector3d& gyro_bias_init = Eigen::Vector3d::Zero());

        /// Clear accumulated motion and restart integration at a new bias linearization point.
        void reset(const Eigen::Vector3d& accel_bias_init, const Eigen::Vector3d& gyro_bias_init);

        /**
         * @brief Integrate one IMU sample over timestep dt [seconds].
         * @param accel_B_meas Raw accelerometer specific force in body frame [m/s^2]
         * @param gyro_B_meas  Raw gyroscope angular rate in body frame [rad/s]
         * @param dt           Sample interval in seconds (must be > 0)
         */
        void integrate(const Eigen::Vector3d& accel_B_meas, const Eigen::Vector3d& gyro_B_meas, double dt);

        /// Bias-corrected relative rotation delta_R(gyro_bias) = delta_R_0 * Exp(dR_dbg * (gyro_bias - gyro_bias_init)).
        Eigen::Matrix3d corrected_delta_R(const Eigen::Vector3d& gyro_bias) const;

        /// Bias-corrected relative velocity delta_v(accel_bias, gyro_bias) in body frame i.
        Eigen::Vector3d corrected_delta_v(const Eigen::Vector3d& accel_bias, const Eigen::Vector3d& gyro_bias) const;

        /// Bias-corrected relative displacement delta_p(accel_bias, gyro_bias) in body frame i.
        Eigen::Vector3d corrected_delta_p(const Eigen::Vector3d& accel_bias, const Eigen::Vector3d& gyro_bias) const;

        /**
         * @brief Dead-reckon the World-frame state at keyframe j given keyframe i's state.
         * Useful for initializing a new keyframe's PoseVariable and velocity before optimization.
         */
        ImuPredictedState predict(
            const Eigen::Vector3d& pos_i_W,
            const Eigen::Matrix3d& dcm_BW_i,
            const Eigen::Vector3d& vel_i_W,
            const Eigen::Vector3d& accel_bias,
            const Eigen::Vector3d& gyro_bias) const;

        /// Convenience overload taking PoseVariable directly (using its initial bias estimate if omitted).
        ImuPredictedState predict(
            const PoseVariable& pose_i,
            const Eigen::Vector3d& vel_i_W,
            const Eigen::Vector3d& accel_bias,
            const Eigen::Vector3d& gyro_bias) const;

        // === Accessors ===
        const Eigen::Matrix3d& delta_R() const { return delta_R_; }
        const Eigen::Vector3d& delta_v() const { return delta_v_; }
        const Eigen::Vector3d& delta_p() const { return delta_p_; }
        double total_dt() const { return total_dt_; }
        int num_samples() const { return num_samples_; }

        /// Correlated 9x9 covariance of [rotation(0..2), velocity(3..5), position(6..8)] in body frame i.
        const Eigen::Matrix<double, 9, 9>& covariance() const { return covariance_; }
        const ImuNoiseParams& params() const { return params_; }
        const Eigen::Vector3d& accel_bias_init() const { return accel_bias_init_; }
        const Eigen::Vector3d& gyro_bias_init() const { return gyro_bias_init_; }

        // Bias sensitivity matrices (partial derivatives of delta_R, delta_v, delta_p w.r.t. bias_a and bias_g)
        const Eigen::Matrix3d& dR_dbg() const { return dR_dbg_; }
        const Eigen::Matrix3d& dv_dba() const { return dv_dba_; }
        const Eigen::Matrix3d& dv_dbg() const { return dv_dbg_; }
        const Eigen::Matrix3d& dp_dba() const { return dp_dba_; }
        const Eigen::Matrix3d& dp_dbg() const { return dp_dbg_; }

    private:
        ImuNoiseParams params_;
        Eigen::Vector3d accel_bias_init_;
        Eigen::Vector3d gyro_bias_init_;

        // Nominal preintegrated relative motion in keyframe i's starting body frame
        Eigen::Matrix3d delta_R_ = Eigen::Matrix3d::Identity();
        Eigen::Vector3d delta_v_ = Eigen::Vector3d::Zero();
        Eigen::Vector3d delta_p_ = Eigen::Vector3d::Zero();
        double total_dt_ = 0.0;
        int num_samples_ = 0;

        // First-order bias sensitivity matrices (how delta_R, delta_v, delta_p shift if bias changes)
        Eigen::Matrix3d dR_dbg_ = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d dv_dba_ = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d dv_dbg_ = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d dp_dba_ = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d dp_dbg_ = Eigen::Matrix3d::Zero();

        // Accumulated 9x9 covariance in state order [rotation(0..2), velocity(3..5), position(6..8)]
        Eigen::Matrix<double, 9, 9> covariance_ = Eigen::Matrix<double, 9, 9>::Zero();
    };

} // namespace factorama
