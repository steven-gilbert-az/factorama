#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "factorama/factor_graph.hpp"
#include "factorama/generic_prior_factor.hpp"
#include "factorama/generic_variable.hpp"
#include "factorama/imu_preintegration_factor.hpp"
#include "factorama/imu_preintegrator.hpp"
#include "factorama/linear_difference_factor.hpp"
#include "factorama/numerical_jacobian.hpp"
#include "factorama/pose_prior_factors.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/random_utils.hpp"
#include "factorama/sparse_optimizer.hpp"

#include <cmath>
#include <memory>
#include <vector>

using namespace factorama;

namespace
{
    struct ImuSample
    {
        Eigen::Vector3d accel_B;
        Eigen::Vector3d gyro_B;
        double dt;
    };

    // Simulate exact discrete body kinematics matching the preintegrator step so
    // ground-truth poses, velocities, and raw IMU readings are self-consistent.
    struct SimSegment
    {
        Eigen::Vector3d pos_i, vel_i, pos_j, vel_j;
        Eigen::Matrix3d dcm_BW_i, dcm_BW_j;
        std::vector<ImuSample> samples;
    };

    SimSegment simulate_imu_segment(
        const Eigen::Vector3d& pos_i,
        const Eigen::Matrix3d& dcm_BW_i,
        const Eigen::Vector3d& vel_i,
        const Eigen::Vector3d& accel_bias_true,
        const Eigen::Vector3d& gyro_bias_true,
        const Eigen::Vector3d& gravity_W,
        int num_steps,
        double dt,
        double t_start = 0.0)
    {
        SimSegment seg;
        seg.pos_i = pos_i;
        seg.dcm_BW_i = dcm_BW_i;
        seg.vel_i = vel_i;

        Eigen::Vector3d p = pos_i;
        Eigen::Matrix3d R_BW = dcm_BW_i;
        Eigen::Vector3d v = vel_i;

        for (int k = 0; k < num_steps; ++k) {
            const double t = t_start + k * dt;
            // Smoothly varying body-frame specific force and angular velocity
            const Eigen::Vector3d a_W(
                1.2 * std::cos(0.9 * t),
                0.8 * std::sin(1.1 * t),
                -0.4 * std::sin(0.7 * t));
            const Eigen::Vector3d omega_B(
                0.25 * std::sin(0.8 * t) + 0.1,
                -0.20 * std::cos(0.6 * t),
                0.35);

            // True specific force measured by accelerometer in body frame
            const Eigen::Vector3d specific_force_B = R_BW * (a_W - gravity_W);
            const Eigen::Vector3d accel_meas = specific_force_B + accel_bias_true;
            const Eigen::Vector3d gyro_meas = omega_B + gyro_bias_true;
            seg.samples.push_back({accel_meas, gyro_meas, dt});

            // Advance world state with the exact same step integration
            const Eigen::Matrix3d R_WB = R_BW.transpose();
            p += v * dt + 0.5 * gravity_W * (dt * dt) + 0.5 * R_WB * specific_force_B * (dt * dt);
            v += gravity_W * dt + R_WB * specific_force_B * dt;
            R_BW = ExpMapSO3(-omega_B * dt) * R_BW;
        }

        seg.pos_j = p;
        seg.dcm_BW_j = R_BW;
        seg.vel_j = v;
        return seg;
    }
} // namespace

TEST_CASE("SO(3) right Jacobian is exact inverse of Jl_inv(-omega)", "[imu_preintegration]")
{
    for (const Eigen::Vector3d& w : {
             Eigen::Vector3d(0.0, 0.0, 0.0),
             Eigen::Vector3d(1e-7, -2e-7, 3e-7),
             Eigen::Vector3d(0.3, -0.5, 0.8),
             Eigen::Vector3d(-1.1, 0.7, -0.4)}) {
        const Eigen::Matrix3d Jr = compute_right_jacobian_so3(w);
        const Eigen::Matrix3d Jr_inv = compute_inverse_left_jacobian_so3(-w);
        CHECK((Jr * Jr_inv - Eigen::Matrix3d::Identity()).norm() < 1e-12);
    }
}

TEST_CASE("ImuPreintegrator stationary NED and curved trajectory prediction", "[imu_preintegration]")
{
    ImuNoiseParams params;
    // Stationary upright drone in NED (g = [0, 0, +9.81] => accel measures [0, 0, -9.81])
    ImuPreintegrator stat(params);
    for (int i = 0; i < 50; ++i) {
        stat.integrate(Eigen::Vector3d(0.0, 0.0, -9.81), Eigen::Vector3d::Zero(), 0.01);
    }
    const auto pred_stat = stat.predict(
        Eigen::Vector3d(1.0, 2.0, -5.0),
        Eigen::Matrix3d::Identity(),
        Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero(),
        Eigen::Vector3d::Zero());
    CHECK((pred_stat.pos_W - Eigen::Vector3d(1.0, 2.0, -5.0)).norm() < 1e-10);
    CHECK(pred_stat.vel_W.norm() < 1e-10);
    CHECK((pred_stat.dcm_BW - Eigen::Matrix3d::Identity()).norm() < 1e-12);
    CHECK(stat.total_dt() == Catch::Approx(0.5));
    CHECK(stat.num_samples() == 50);

    // 3D curved accelerating & rotating segment with non-zero biases
    const Eigen::Vector3d ba_true(0.12, -0.08, 0.05);
    const Eigen::Vector3d bg_true(0.02, -0.01, 0.015);
    const auto seg = simulate_imu_segment(
        Eigen::Vector3d(2.0, -1.0, -10.0),
        ExpMapSO3(Eigen::Vector3d(0.1, -0.2, 0.4)),
        Eigen::Vector3d(3.0, -0.5, 0.2),
        ba_true, bg_true, params.gravity_W, 40, 0.01);

    ImuPreintegrator preint(params, ba_true, bg_true);
    for (const auto& s : seg.samples) {
        preint.integrate(s.accel_B, s.gyro_B, s.dt);
    }
    const auto pred = preint.predict(seg.pos_i, seg.dcm_BW_i, seg.vel_i, ba_true, bg_true);
    CHECK((pred.pos_W - seg.pos_j).norm() < 1e-10);
    CHECK((pred.vel_W - seg.vel_j).norm() < 1e-10);
    CHECK(LogMapSO3(pred.dcm_BW * seg.dcm_BW_j.transpose()).norm() < 1e-10);
}

TEST_CASE("ImuPreintegrator bias sensitivity matrices match finite differences", "[imu_preintegration]")
{
    ImuNoiseParams params;
    const Eigen::Vector3d ba0(0.05, -0.04, 0.03);
    const Eigen::Vector3d bg0(0.01, -0.02, 0.015);
    const auto seg = simulate_imu_segment(
        Eigen::Vector3d::Zero(),
        ExpMapSO3(Eigen::Vector3d(0.2, 0.1, -0.3)),
        Eigen::Vector3d(1.5, 0.5, -0.2),
        ba0, bg0, params.gravity_W, 30, 0.01);

    auto run_preint = [&](const Eigen::Vector3d& ba, const Eigen::Vector3d& bg) {
        ImuPreintegrator p(params, ba, bg);
        for (const auto& s : seg.samples) p.integrate(s.accel_B, s.gyro_B, s.dt);
        return p;
    };

    const auto base = run_preint(ba0, bg0);
    const double eps = 1e-6;

    Eigen::Matrix3d num_dv_dba, num_dp_dba;
    Eigen::Matrix3d num_dR_dbg, num_dv_dbg, num_dp_dbg;
    for (int col = 0; col < 3; ++col) {
        Eigen::Vector3d e = Eigen::Vector3d::Zero();
        e[col] = eps;

        const auto pa_p = run_preint(ba0 + e, bg0);
        const auto pa_m = run_preint(ba0 - e, bg0);
        num_dv_dba.col(col) = (pa_p.delta_v() - pa_m.delta_v()) / (2.0 * eps);
        num_dp_dba.col(col) = (pa_p.delta_p() - pa_m.delta_p()) / (2.0 * eps);

        const auto pg_p = run_preint(ba0, bg0 + e);
        const auto pg_m = run_preint(ba0, bg0 - e);
        num_dR_dbg.col(col) = LogMapSO3(pg_m.delta_R().transpose() * pg_p.delta_R()) / (2.0 * eps);
        num_dv_dbg.col(col) = (pg_p.delta_v() - pg_m.delta_v()) / (2.0 * eps);
        num_dp_dbg.col(col) = (pg_p.delta_p() - pg_m.delta_p()) / (2.0 * eps);
    }

    CHECK((base.dR_dbg() - num_dR_dbg).norm() < 1e-5);
    CHECK((base.dv_dba() - num_dv_dba).norm() < 1e-5);
    CHECK((base.dv_dbg() - num_dv_dbg).norm() < 1e-5);
    CHECK((base.dp_dba() - num_dp_dba).norm() < 1e-5);
    CHECK((base.dp_dbg() - num_dp_dbg).norm() < 1e-5);
}

TEST_CASE("ImuPreintegrationFactor analytical Jacobians match numerical Jacobians", "[imu_preintegration]")
{
    ImuNoiseParams params;
    const Eigen::Vector3d ba_init(0.05, -0.02, 0.01);
    const Eigen::Vector3d bg_init(-0.01, 0.02, 0.005);
    const auto seg = simulate_imu_segment(
        Eigen::Vector3d(1.0, -2.0, -5.0),
        ExpMapSO3(Eigen::Vector3d(0.15, -0.25, 0.35)),
        Eigen::Vector3d(2.0, 1.0, -0.5),
        ba_init, bg_init, params.gravity_W, 25, 0.01);

    ImuPreintegrator preint(params, ba_init, bg_init);
    for (const auto& s : seg.samples) {
        preint.integrate(s.accel_B, s.gyro_B, s.dt);
    }

    // Perturb ALL five variables away from the exact solution (including non-zero bias shift)
    auto pose_i = std::make_shared<PoseVariable>(1, seg.pos_i + Eigen::Vector3d(0.2, -0.1, 0.15),
                                                 ExpMapSO3(Eigen::Vector3d(0.08, -0.05, 0.04)) * seg.dcm_BW_i);
    auto vel_i = std::make_shared<GenericVariable>(2, seg.vel_i + Eigen::Vector3d(-0.3, 0.2, 0.1));
    auto pose_j = std::make_shared<PoseVariable>(3, seg.pos_j + Eigen::Vector3d(-0.15, 0.25, -0.1),
                                                 ExpMapSO3(Eigen::Vector3d(-0.06, 0.09, -0.05)) * seg.dcm_BW_j);
    auto vel_j = std::make_shared<GenericVariable>(4, seg.vel_j + Eigen::Vector3d(0.25, -0.15, 0.2));
    Eigen::Matrix<double, 6, 1> shifted_bias;
    shifted_bias << ba_init + Eigen::Vector3d(0.08, -0.05, 0.06),
                    bg_init + Eigen::Vector3d(0.03, -0.04, 0.02);
    auto bias_i = std::make_shared<GenericVariable>(5, shifted_bias);

    auto factor = std::make_shared<ImuPreintegrationFactor>(10, pose_i, vel_i, pose_j, vel_j, bias_i, preint);
    CHECK(factor->type() == FactorType::imu_preintegration);
    CHECK(factor->type_name() == "imu_preintegration");
    CHECK(factor->residual_size() == 9);
    CHECK(factor->dt() == Catch::Approx(0.25));

    std::vector<Eigen::MatrixXd> J_analytic;
    std::vector<Eigen::MatrixXd> J_numeric;
    factor->compute_jacobians(J_analytic);
    ComputeNumericalJacobians(*factor, J_numeric);

    REQUIRE(J_analytic.size() == 5);
    REQUIRE(J_numeric.size() == 5);
    for (size_t i = 0; i < 5; ++i) {
        CAPTURE(i);
        REQUIRE(J_analytic[i].rows() == J_numeric[i].rows());
        REQUIRE(J_analytic[i].cols() == J_numeric[i].cols());
        const double max_err = (J_analytic[i] - J_numeric[i]).cwiseAbs().maxCoeff();
        const double scale = std::max(1.0, J_numeric[i].cwiseAbs().maxCoeff());
        CHECK(max_err / scale < 1e-5);
    }

    // Constant variable check: pose_i marked constant produces an empty Jacobian block
    pose_i->set_constant(true);
    factor->compute_jacobians(J_analytic);
    CHECK(J_analytic[0].size() == 0);
    CHECK(J_analytic[2].size() == 54);
}

TEST_CASE("Multi-keyframe 3D optimization recovers trajectory, velocities, and unknown IMU biases", "[imu_preintegration]")
{
    ImuNoiseParams params;
    params.gyro_noise_density = 5e-4;
    params.accel_noise_density = 5e-3;

    const Eigen::Vector3d ba_true(0.15, -0.10, 0.08);
    const Eigen::Vector3d bg_true(0.02, -0.015, 0.01);

    const int num_kfs = 5;
    const int samples_per_kf = 40;
    const double dt = 0.01; // 0.4s per keyframe interval, 1.6s total flight

    std::vector<Eigen::Vector3d> gt_pos(num_kfs);
    std::vector<Eigen::Matrix3d> gt_R_BW(num_kfs);
    std::vector<Eigen::Vector3d> gt_vel(num_kfs);
    std::vector<ImuPreintegrator> preints;

    gt_pos[0] = Eigen::Vector3d(0.0, 0.0, -10.0);
    gt_R_BW[0] = ExpMapSO3(Eigen::Vector3d(0.05, -0.1, 0.2));
    gt_vel[0] = Eigen::Vector3d(2.0, -0.5, 0.1);

    // Preintegrate starting from ZERO bias guess (optimizer must discover ba_true and bg_true!)
    for (int k = 0; k + 1 < num_kfs; ++k) {
        const auto seg = simulate_imu_segment(
            gt_pos[k], gt_R_BW[k], gt_vel[k],
            ba_true, bg_true, params.gravity_W,
            samples_per_kf, dt, k * samples_per_kf * dt);
        gt_pos[k + 1] = seg.pos_j;
        gt_R_BW[k + 1] = seg.dcm_BW_j;
        gt_vel[k + 1] = seg.vel_j;

        ImuPreintegrator p(params, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
        for (const auto& s : seg.samples) p.integrate(s.accel_B, s.gyro_B, s.dt);
        preints.push_back(p);
    }

    FactorGraph graph;
    std::vector<std::shared_ptr<PoseVariable>> poses;
    std::vector<std::shared_ptr<GenericVariable>> vels;
    std::vector<std::shared_ptr<GenericVariable>> biases;

    for (int k = 0; k < num_kfs; ++k) {
        // Deliberately perturb initial guesses
        const Eigen::Vector3d pos_init = gt_pos[k] + Eigen::Vector3d(0.3, -0.25, 0.2);
        const Eigen::Matrix3d R_init = ExpMapSO3(Eigen::Vector3d(0.04, -0.03, 0.05)) * gt_R_BW[k];
        const Eigen::Vector3d vel_init = gt_vel[k] + Eigen::Vector3d(-0.4, 0.3, -0.2);
        poses.push_back(graph.emplace_variable<PoseVariable>(pos_init, R_init));
        vels.push_back(graph.emplace_variable<GenericVariable>(vel_init));
        biases.push_back(graph.emplace_variable<GenericVariable>(Eigen::VectorXd::Zero(6)));

        // Pose priors (analogous to visual/GPS constraints pinning the trajectory)
        graph.emplace_factor<PosePriorFactor>(poses[k], gt_pos[k], gt_R_BW[k], 0.01, 0.005);
    }

    for (int k = 0; k + 1 < num_kfs; ++k) {
        graph.emplace_factor<ImuPreintegrationFactor>(
            poses[k], vels[k], poses[k + 1], vels[k + 1], biases[k], preints[k]);
        // Bias random walk between consecutive keyframes using existing LinearDifferenceFactor
        graph.emplace_factor<LinearDifferenceFactor>(biases[k], biases[k + 1], 1e-4);
    }

    graph.finalize_structure();
    SparseOptimizer optimizer;
    OptimizerSettings settings;
    settings.method = OptimizerMethod::LevenbergMarquardt;
    settings.max_num_iterations = 50;
    optimizer.setup(std::make_shared<FactorGraph>(graph), settings);
    optimizer.optimize();

    // Check poses, velocities, and discovered IMU biases all converge to ground truth
    for (int k = 0; k < num_kfs; ++k) {
        CHECK((poses[k]->pos_W() - gt_pos[k]).norm() < 1e-3);
        CHECK(LogMapSO3(poses[k]->dcm_CW() * gt_R_BW[k].transpose()).norm() < 1e-3);
        CHECK((vels[k]->value() - gt_vel[k]).norm() < 5e-3);
        CHECK((biases[k]->value().segment<3>(0) - ba_true).norm() < 5e-3);
        CHECK((biases[k]->value().segment<3>(3) - bg_true).norm() < 2e-3);
    }
}
