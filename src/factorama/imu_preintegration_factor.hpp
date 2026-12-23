#pragma once

#include "factorama/base_types.hpp"
#include "factorama/imu_preintegrator.hpp"
#include "factorama/pose_variable.hpp"
#include <memory>
#include <vector>

namespace factorama
{

    /**
     * @brief 9-DOF preintegrated IMU constraint connecting two keyframes and the starting IMU bias.
     *
     * Connects 5 variables:
     *   0. pose_i  (PoseVariable, 6 DOF: body position in World + World-to-Body rotation dcm_CW)
     *   1. vel_i   (3D Variable, e.g. GenericVariable(3): body velocity in World frame at keyframe i)
     *   2. pose_j  (PoseVariable, 6 DOF: body position + rotation at keyframe j)
     *   3. vel_j   (3D Variable, e.g. GenericVariable(3): body velocity in World frame at keyframe j)
     *   4. bias_i  (6D Variable, e.g. GenericVariable(6): [accel_bias(0..2), gyro_bias(3..5)] at keyframe i)
     *
     * Computes a 9D physical error in keyframe i's body frame, ordered [rotation(0..2), velocity(3..5), position(6..8)]:
     *   r_rot = LogMapSO3( delta_R^T * R_i * R_j^T )
     *   r_vel = R_i * (v_j - v_i - g * dt) - delta_v
     *   r_pos = R_i * (p_j - p_i - v_i * dt - 0.5 * g * dt^2) - delta_p
     *
     * where R_i = pose_i->dcm_CW() (World->Body i) and (delta_R, delta_v, delta_p) are bias-corrected
     * from the ImuPreintegrator. The base Factor class weights this 9D residual using the full correlated
     * 9x9 covariance propagated by the ImuPreintegrator.
     *
     * Tip for IMU bias random walk:
     *   Connect consecutive bias variables (bias_i, bias_j) with Factorama's existing LinearDifferenceFactor
     *   using sigma_rw * sqrt(dt). That is mathematically equivalent to GTSAM's 15D CombinedImuFactor while
     *   keeping each factor small and easy to inspect.
     */
    class ImuPreintegrationFactor final : public Factor
    {
    public:
        ImuPreintegrationFactor(
            int id,
            std::shared_ptr<PoseVariable> pose_i,
            std::shared_ptr<Variable> vel_i,
            std::shared_ptr<PoseVariable> pose_j,
            std::shared_ptr<Variable> vel_j,
            std::shared_ptr<Variable> bias_i,
            const ImuPreintegrator& preintegrator);

        int residual_size() const override { return 9; }
        FactorType::FactorTypeEnum type() const override { return FactorType::imu_preintegration; }
        std::string name() const override;
        std::vector<std::shared_ptr<Variable>> variables() override;

        /// Total integration time covered by this factor [seconds].
        double dt() const { return preint_.total_dt(); }
        /// Snapshot of the preintegrated measurement stored inside this factor.
        const ImuPreintegrator& preintegrator() const { return preint_; }

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<PoseVariable> pose_i_;
        std::shared_ptr<Variable> vel_i_;
        std::shared_ptr<PoseVariable> pose_j_;
        std::shared_ptr<Variable> vel_j_;
        std::shared_ptr<Variable> bias_i_;
        ImuPreintegrator preint_;
    };

} // namespace factorama
