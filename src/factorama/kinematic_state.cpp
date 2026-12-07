#include "factorama/kinematic_state.hpp"
#include "factorama/linear_difference_factor.hpp"
#include "factorama/orientation_between_factor.hpp"
#include "factorama/random_utils.hpp"
#include "factorama/trapezoidal_integration_factor.hpp"
#include <cmath>
#include <stdexcept>

namespace factorama
{

    namespace
    {
        constexpr double SQRT_12 = 3.4641016151377544; // sqrt(12.0)

        Eigen::Vector3d average_optional_vec(const std::optional<Eigen::Vector3d>& a,
                                             const std::optional<Eigen::Vector3d>& b)
        {
            if (a.has_value() && b.has_value()) {
                return 0.5 * (*a + *b);
            }
            if (a.has_value()) {
                return *a;
            }
            if (b.has_value()) {
                return *b;
            }
            return Eigen::Vector3d::Zero();
        }

        void connect_linear_kinematics(FactorGraph& graph, Variable *pos_1, Variable *pos_2,
                                       const std::shared_ptr<GenericVariable>& vel_1,
                                       const std::shared_ptr<GenericVariable>& vel_2,
                                       const std::optional<Eigen::Vector3d>& accel_1,
                                       const std::optional<Eigen::Vector3d>& accel_2,
                                       double dt, const KinematicSigmas& sigmas,
                                       std::vector<std::shared_ptr<Factor>>& created)
        {
            if (pos_1 == nullptr || pos_2 == nullptr) {
                throw std::invalid_argument("connect_kinematics: state variables cannot be nullptr");
            }
            if (!std::isfinite(dt) || dt <= 0.0) {
                throw std::invalid_argument("connect_kinematics: s2.time must be strictly greater than s1.time");
            }

            const bool has_vel_1 = (vel_1 != nullptr);
            const bool has_vel_2 = (vel_2 != nullptr);
            if (has_vel_1 != has_vel_2) {
                throw std::invalid_argument("connect_kinematics: both states must either have vel or omit vel");
            }

            if (!has_vel_1) {
                if (accel_1.has_value() || accel_2.has_value()) {
                    throw std::invalid_argument("connect_kinematics: accel metadata requires velocity variables");
                }
                double sigma_p = 0.0;
                if (sigmas.mode == KinematicSigmas::Mode::PosRandomWalk) {
                    sigma_p = sigmas.sigma_pos * std::sqrt(dt);
                } else if (sigmas.mode == KinematicSigmas::Mode::PerStep) {
                    sigma_p = sigmas.sigma_pos;
                } else {
                    throw std::invalid_argument(
                        "connect_kinematics: from_accel_noise requires velocity variables; use from_pos_random_walk or per_step");
                }
                created.push_back(graph.emplace_factor<LinearDifferenceFactor>(pos_1, pos_2, sigma_p, 0, 3));
                return;
            }

            if (vel_1->size() != 3 || vel_2->size() != 3) {
                throw std::invalid_argument("connect_kinematics: velocity variables must be 3D");
            }

            double sigma_p = 0.0;
            double sigma_v = 0.0;
            if (sigmas.mode == KinematicSigmas::Mode::AccelNoise) {
                const double sqrt_dt = std::sqrt(dt);
                sigma_v = sigmas.sigma_vel * sqrt_dt;
                sigma_p = (sigmas.sigma_vel * dt * sqrt_dt) / SQRT_12;
            } else if (sigmas.mode == KinematicSigmas::Mode::PerStep) {
                if (!std::isfinite(sigmas.sigma_vel) || sigmas.sigma_vel <= 0.0) {
                    throw std::invalid_argument(
                        "connect_kinematics: per_step requires sigma_vel > 0 for states with velocity");
                }
                sigma_p = sigmas.sigma_pos;
                sigma_v = sigmas.sigma_vel;
            } else {
                throw std::invalid_argument(
                    "connect_kinematics: from_pos_random_walk cannot be used with velocity states; use from_accel_noise or per_step");
            }

            created.push_back(
                graph.emplace_factor<TrapezoidalIntegrationFactor>(pos_1, pos_2, vel_1.get(), vel_2.get(), dt, sigma_p, 0));

            const Eigen::Vector3d a_avg = average_optional_vec(accel_1, accel_2);
            const Eigen::VectorXd delta_v = a_avg * dt;
            created.push_back(
                graph.emplace_factor<LinearDifferenceFactor>(vel_1.get(), vel_2.get(), delta_v, sigma_v, 0));
        }
    } // namespace

    KinematicSigmas KinematicSigmas::from_accel_noise(double sigma_accel, double sigma_angular_rate)
    {
        if (!std::isfinite(sigma_accel) || sigma_accel <= 0.0) {
            throw std::invalid_argument("KinematicSigmas::from_accel_noise: sigma_accel must be finite and > 0");
        }
        if (!std::isfinite(sigma_angular_rate) || sigma_angular_rate < 0.0) {
            throw std::invalid_argument(
                "KinematicSigmas::from_accel_noise: sigma_angular_rate must be finite and >= 0");
        }
        KinematicSigmas s;
        s.mode = Mode::AccelNoise;
        s.sigma_vel = sigma_accel;
        s.sigma_rot = sigma_angular_rate;
        return s;
    }

    KinematicSigmas KinematicSigmas::from_pos_random_walk(double sigma_pos_rate, double sigma_angular_rate)
    {
        if (!std::isfinite(sigma_pos_rate) || sigma_pos_rate <= 0.0) {
            throw std::invalid_argument("KinematicSigmas::from_pos_random_walk: sigma_pos_rate must be finite and > 0");
        }
        if (!std::isfinite(sigma_angular_rate) || sigma_angular_rate < 0.0) {
            throw std::invalid_argument(
                "KinematicSigmas::from_pos_random_walk: sigma_angular_rate must be finite and >= 0");
        }
        KinematicSigmas s;
        s.mode = Mode::PosRandomWalk;
        s.sigma_pos = sigma_pos_rate;
        s.sigma_rot = sigma_angular_rate;
        return s;
    }

    KinematicSigmas KinematicSigmas::per_step(double sigma_pos, double sigma_vel, double sigma_rot)
    {
        if (!std::isfinite(sigma_pos) || sigma_pos <= 0.0) {
            throw std::invalid_argument("KinematicSigmas::per_step: sigma_pos must be finite and > 0");
        }
        if (!std::isfinite(sigma_vel) || sigma_vel < 0.0) {
            throw std::invalid_argument("KinematicSigmas::per_step: sigma_vel must be finite and >= 0");
        }
        if (!std::isfinite(sigma_rot) || sigma_rot < 0.0) {
            throw std::invalid_argument("KinematicSigmas::per_step: sigma_rot must be finite and >= 0");
        }
        KinematicSigmas s;
        s.mode = Mode::PerStep;
        s.sigma_pos = sigma_pos;
        s.sigma_vel = sigma_vel;
        s.sigma_rot = sigma_rot;
        return s;
    }

    PositionKinematicState PositionKinematicState::create(FactorGraph& graph, double time,
                                                          const Eigen::Vector3d& pos_init,
                                                          std::optional<Eigen::Vector3d> vel_init,
                                                          std::optional<Eigen::Vector3d> accel)
    {
        if (!vel_init.has_value() && accel.has_value()) {
            throw std::invalid_argument("PositionKinematicState::create: accel metadata requires vel_init");
        }
        PositionKinematicState s;
        s.time = time;
        s.pos = graph.emplace_variable<PositionVariable>(pos_init);
        if (vel_init.has_value()) {
            s.vel = graph.emplace_variable<GenericVariable>(Eigen::VectorXd(*vel_init));
        }
        s.accel = accel;
        return s;
    }

    Eigen::Vector3d PositionKinematicState::predict_pos(double dt) const
    {
        if (pos == nullptr) {
            throw std::runtime_error("PositionKinematicState::predict_pos: pos is nullptr");
        }
        Eigen::Vector3d p = pos->pos_W();
        if (vel != nullptr) {
            p += vel->value().head<3>() * dt;
            if (accel.has_value()) {
                p += 0.5 * (*accel) * dt * dt;
            }
        }
        return p;
    }

    Eigen::Vector3d PositionKinematicState::predict_vel(double dt) const
    {
        if (vel == nullptr) {
            throw std::runtime_error("PositionKinematicState::predict_vel: vel is nullptr");
        }
        Eigen::Vector3d v = vel->value().head<3>();
        if (accel.has_value()) {
            v += (*accel) * dt;
        }
        return v;
    }

    PoseKinematicState PoseKinematicState::create(FactorGraph& graph, double time,
                                                  const Eigen::Vector3d& pos_init,
                                                  const Eigen::Matrix3d& dcm_CW_init,
                                                  std::optional<Eigen::Vector3d> vel_init,
                                                  std::optional<Eigen::Vector3d> accel,
                                                  std::optional<Eigen::Vector3d> angular_velocity)
    {
        if (!vel_init.has_value() && accel.has_value()) {
            throw std::invalid_argument("PoseKinematicState::create: accel metadata requires vel_init");
        }
        PoseKinematicState s;
        s.time = time;
        s.pose = graph.emplace_variable<PoseVariable>(pos_init, dcm_CW_init);
        if (vel_init.has_value()) {
            s.vel = graph.emplace_variable<GenericVariable>(Eigen::VectorXd(*vel_init));
        }
        s.accel = accel;
        s.angular_velocity = angular_velocity;
        return s;
    }

    Eigen::Vector3d PoseKinematicState::predict_pos(double dt) const
    {
        if (pose == nullptr) {
            throw std::runtime_error("PoseKinematicState::predict_pos: pose is nullptr");
        }
        Eigen::Vector3d p = pose->pos_W();
        if (vel != nullptr) {
            p += vel->value().head<3>() * dt;
            if (accel.has_value()) {
                p += 0.5 * (*accel) * dt * dt;
            }
        }
        return p;
    }

    Eigen::Vector3d PoseKinematicState::predict_vel(double dt) const
    {
        if (vel == nullptr) {
            throw std::runtime_error("PoseKinematicState::predict_vel: vel is nullptr");
        }
        Eigen::Vector3d v = vel->value().head<3>();
        if (accel.has_value()) {
            v += (*accel) * dt;
        }
        return v;
    }

    Eigen::Matrix3d PoseKinematicState::predict_dcm_CW(double dt) const
    {
        if (pose == nullptr) {
            throw std::runtime_error("PoseKinematicState::predict_dcm_CW: pose is nullptr");
        }
        if (angular_velocity.has_value()) {
            return ExpMapSO3(-(*angular_velocity) * dt) * pose->dcm_CW();
        }
        return pose->dcm_CW();
    }

    std::vector<std::shared_ptr<Factor>> connect_kinematics(FactorGraph& graph,
                                                            const PositionKinematicState& s1,
                                                            const PositionKinematicState& s2,
                                                            const KinematicSigmas& sigmas)
    {
        std::vector<std::shared_ptr<Factor>> created;
        const double dt = s2.time - s1.time;
        connect_linear_kinematics(graph, s1.pos.get(), s2.pos.get(), s1.vel, s2.vel,
                                  s1.accel, s2.accel, dt, sigmas, created);
        return created;
    }

    std::vector<std::shared_ptr<Factor>> connect_kinematics(FactorGraph& graph,
                                                            const PoseKinematicState& s1,
                                                            const PoseKinematicState& s2,
                                                            const KinematicSigmas& sigmas)
    {
        const double dt = s2.time - s1.time;
        if (sigmas.sigma_rot <= 0.0 &&
            (s1.angular_velocity.has_value() || s2.angular_velocity.has_value())) {
            throw std::invalid_argument(
                "connect_kinematics: angular_velocity metadata requires sigma_rot / sigma_angular_rate > 0");
        }

        std::vector<std::shared_ptr<Factor>> created;
        connect_linear_kinematics(graph, s1.pose.get(), s2.pose.get(), s1.vel, s2.vel,
                                  s1.accel, s2.accel, dt, sigmas, created);

        if (sigmas.sigma_rot > 0.0) {
            const double sigma_rot_step = (sigmas.mode == KinematicSigmas::Mode::PerStep)
                                              ? sigmas.sigma_rot
                                              : (sigmas.sigma_rot * std::sqrt(dt));
            Eigen::Matrix3d dcm_21_expected = Eigen::Matrix3d::Identity();
            if (s1.angular_velocity.has_value() || s2.angular_velocity.has_value()) {
                const Eigen::Vector3d omega_avg = average_optional_vec(s1.angular_velocity, s2.angular_velocity);
                dcm_21_expected = ExpMapSO3(-omega_avg * dt);
            }
            created.push_back(graph.emplace_factor<OrientationBetweenFactor>(
                s1.pose.get(), s2.pose.get(), dcm_21_expected, sigma_rot_step));
        }

        return created;
    }

} // namespace factorama
