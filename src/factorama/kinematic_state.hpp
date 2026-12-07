#pragma once
#include "factorama/factor_graph.hpp"
#include "factorama/generic_variable.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/position_variable.hpp"
#include <Eigen/Dense>
#include <memory>
#include <optional>
#include <vector>

namespace factorama
{

    /**
     * @brief Process-noise configuration for connect_kinematics()
     *
     * Supports exact continuous-time white-noise acceleration (WNA) scaling—where
     * trapezoidal integration diagonalizes the coupled Q(dt) covariance into:
     *   sigma_p(dt) = sigma_accel * dt^(3/2) / sqrt(12)
     *   sigma_v(dt) = sigma_accel * sqrt(dt)
     * as well as position-only random walk and explicit raw per-step sigmas.
     */
    struct KinematicSigmas
    {
        enum class Mode
        {
            AccelNoise,    ///< Continuous-time WNA for pos+vel states
            PosRandomWalk, ///< Continuous-time random walk for pos-only states
            PerStep        ///< Raw per-step standard deviations
        };

        Mode mode = Mode::PerStep;
        double sigma_pos = 0.0; ///< PerStep: pos sigma (m); PosRandomWalk: rate (m / s^(1/2))
        double sigma_vel = 0.0; ///< PerStep: vel sigma (m/s); AccelNoise: accel density (m / s^(3/2))
        double sigma_rot = 0.0; ///< Optional (0 = omit); PerStep: rad; continuous-time: rad / s^(1/2)

        static KinematicSigmas from_accel_noise(double sigma_accel, double sigma_angular_rate = 0.0);
        static KinematicSigmas from_pos_random_walk(double sigma_pos_rate, double sigma_angular_rate = 0.0);
        static KinematicSigmas per_step(double sigma_pos, double sigma_vel = 0.0, double sigma_rot = 0.0);
    };

    /**
     * @brief 3D point kinematic state for target tracking (no orientation)
     *
     * Bundles graph variables owned by FactorGraph with timestamp and optional known
     * world-frame acceleration metadata. All quantities (pos, vel, accel) are in world frame.
     */
    struct PositionKinematicState
    {
        double time = 0.0;
        std::shared_ptr<PositionVariable> pos;
        std::shared_ptr<GenericVariable> vel;  ///< Optional 3D world-frame velocity (nullptr = pos-only)
        std::optional<Eigen::Vector3d> accel;  ///< Optional known 3D world-frame acceleration

        static PositionKinematicState create(FactorGraph& graph, double time, const Eigen::Vector3d& pos_init,
                                             std::optional<Eigen::Vector3d> vel_init = std::nullopt,
                                             std::optional<Eigen::Vector3d> accel = std::nullopt);

        Eigen::Vector3d predict_pos(double dt) const;
        Eigen::Vector3d predict_vel(double dt) const;
    };

    /**
     * @brief 6-DOF pose kinematic state for ownship SLAM/SFM trajectories
     *
     * Bundles a PoseVariable and optional world-frame velocity with timestamp and optional
     * known inputs. Position, velocity, and acceleration are in world frame;
     * angular_velocity is body-frame omega_C matching PoseVariable::dcm_CW().
     */
    struct PoseKinematicState
    {
        double time = 0.0;
        std::shared_ptr<PoseVariable> pose;
        std::shared_ptr<GenericVariable> vel;             ///< Optional 3D world-frame velocity (nullptr = pose-only)
        std::optional<Eigen::Vector3d> accel;             ///< Optional known 3D world-frame acceleration
        std::optional<Eigen::Vector3d> angular_velocity;  ///< Optional known 3D body-frame angular velocity (omega_C)

        static PoseKinematicState create(FactorGraph& graph, double time, const Eigen::Vector3d& pos_init,
                                         const Eigen::Matrix3d& dcm_CW_init,
                                         std::optional<Eigen::Vector3d> vel_init = std::nullopt,
                                         std::optional<Eigen::Vector3d> accel = std::nullopt,
                                         std::optional<Eigen::Vector3d> angular_velocity = std::nullopt);

        Eigen::Vector3d predict_pos(double dt) const;
        Eigen::Vector3d predict_vel(double dt) const;
        Eigen::Matrix3d predict_dcm_CW(double dt) const;
    };

    /**
     * @brief Wire kinematic transition factors between two consecutive PositionKinematicStates
     * @return The factors added to graph (so callers can attach kernels or inspect/remove them)
     */
    std::vector<std::shared_ptr<Factor>> connect_kinematics(FactorGraph& graph,
                                                            const PositionKinematicState& s1,
                                                            const PositionKinematicState& s2,
                                                            const KinematicSigmas& sigmas);

    /**
     * @brief Wire linear and (if sigma_rot > 0) orientation transition factors between two PoseKinematicStates
     * @return The factors added to graph (so callers can attach kernels or inspect/remove them)
     */
    std::vector<std::shared_ptr<Factor>> connect_kinematics(FactorGraph& graph,
                                                            const PoseKinematicState& s1,
                                                            const PoseKinematicState& s2,
                                                            const KinematicSigmas& sigmas);

} // namespace factorama
