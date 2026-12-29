#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include <iostream>

// Include generated docstrings (if available)
#ifdef __has_include
#if __has_include("docstring.hpp")
#include "docstring.hpp"
#endif
#endif

// Fallback macro for when docstrings aren't available
#ifndef DOC
#define DOC(...) ""
#endif

// Factorama includes
#include <factorama/base_types.hpp>
#include <factorama/factor_graph.hpp>
#include <factorama/sparse_optimizer.hpp>
#include <factorama/pose_variable.hpp>
#include <factorama/similarity_transform_variable.hpp>
#include <factorama/pose_2d_variable.hpp>
#include <factorama/position_variable.hpp>
#include <factorama/generic_variable.hpp>
#include <factorama/rotation_variable.hpp>
#include <factorama/inverse_range_variable.hpp>
#include <factorama/plane_variable.hpp>
#include <factorama/bearing_observation_factor.hpp>
#include <factorama/bearing_observation_factor_2d.hpp>
#include <factorama/range_bearing_factor_2d.hpp>
#include <factorama/generic_prior_factor.hpp>
#include <factorama/inverse_range_bearing_factor.hpp>
#include <factorama/generic_between_factor.hpp>
#include <factorama/linear_velocity_factor.hpp>
#include <factorama/linear_difference_factor.hpp>
#include <factorama/trapezoidal_integration_factor.hpp>
#include <factorama/imu_preintegrator.hpp>
#include <factorama/imu_preintegration_factor.hpp>
#include <factorama/orientation_between_factor.hpp>
#include <factorama/kinematic_state.hpp>
#include <factorama/pose_prior_factors.hpp>
#include <factorama/pose_2d_prior_factor.hpp>
#include <factorama/pose_2d_between_factor.hpp>
#include <factorama/pose_between_factors.hpp>
#include <factorama/rotation_prior_factor.hpp>
#include <factorama/bearing_projection_factor_2d.hpp>
#include <factorama/plane_factor.hpp>
#include <factorama/plane_prior_factor.hpp>
#include <factorama/coordinate_transform_factor.hpp>
#include <factorama/marginalization_prior_factor.hpp>
#include <factorama/random_utils.hpp>

namespace py = pybind11;

PYBIND11_MODULE(_factorama, m) {
    m.doc() = "Factorama Python bindings - factor graph optimization library";

    // Bind enums
    py::enum_<factorama::VariableType::VariableTypeEnum>(m, "VariableType")
        .value("none", factorama::VariableType::none)
        .value("pose", factorama::VariableType::pose)
        .value("position", factorama::VariableType::position)
        .value("inverse_range_landmark", factorama::VariableType::inverse_range_landmark)
        .value("extrinsic_rotation", factorama::VariableType::extrinsic_rotation)
        .value("generic", factorama::VariableType::generic)
        .value("plane", factorama::VariableType::plane)
        .value("pose_2d", factorama::VariableType::pose_2d)
        .value("similarity_transform", factorama::VariableType::similarity_transform);

    py::enum_<factorama::FactorType::FactorTypeEnum>(m, "FactorType")
        .value("none", factorama::FactorType::none)
        .value("bearing_observation", factorama::FactorType::bearing_observation)
        .value("inverse_range_bearing", factorama::FactorType::inverse_range_bearing)
        .value("generic_prior", factorama::FactorType::generic_prior)
        .value("generic_between", factorama::FactorType::generic_between)
        .value("pose_position_prior", factorama::FactorType::pose_position_prior)
        .value("pose_orientation_prior", factorama::FactorType::pose_orientation_prior)
        .value("pose_position_between", factorama::FactorType::pose_position_between)
        .value("pose_orientation_between", factorama::FactorType::pose_orientation_between)
        .value("plane_factor", factorama::FactorType::plane_factor)
        .value("plane_prior", factorama::FactorType::plane_prior)
        .value("bearing_observation_2d", factorama::FactorType::bearing_observation_2d)
        .value("range_bearing_2d", factorama::FactorType::range_bearing_2d)
        .value("pose_2d_prior", factorama::FactorType::pose_2d_prior)
        .value("pose_2d_between", factorama::FactorType::pose_2d_between)
        .value("rotation_prior", factorama::FactorType::rotation_prior)
        .value("bearing_projection_2d", factorama::FactorType::bearing_projection_2d)
        .value("coordinate_transform", factorama::FactorType::coordinate_transform)
        .value("linear_velocity", factorama::FactorType::linear_velocity)
        .value("linear_difference", factorama::FactorType::linear_difference)
        .value("orientation_between", factorama::FactorType::orientation_between)
        .value("trapezoidal_integration", factorama::FactorType::trapezoidal_integration)
        .value("pose_prior", factorama::FactorType::pose_prior)
        .value("pose_between", factorama::FactorType::pose_between)
        .value("marginalization_prior", factorama::FactorType::marginalization_prior)
        .value("imu_preintegration", factorama::FactorType::imu_preintegration)
        .value("custom", factorama::FactorType::custom);

    // Bind base classes
    py::class_<factorama::Variable, std::shared_ptr<factorama::Variable>>(m, "Variable", DOC(factorama, Variable))
        .def("id", &factorama::Variable::id, DOC(factorama, Variable, id))
        .def("size", &factorama::Variable::size)
        .def("value", &factorama::Variable::value, py::return_value_policy::reference)
        .def("set_value_from_vector", &factorama::Variable::set_value_from_vector)
        .def("apply_increment", &factorama::Variable::apply_increment)
        .def("difference_from", &factorama::Variable::difference_from, py::arg("reference"))
        .def("type", &factorama::Variable::type)
        .def("type_name", &factorama::Variable::type_name)
        .def("name", &factorama::Variable::name)
        .def("is_constant", &factorama::Variable::is_constant)
        .def("set_constant", &factorama::Variable::set_constant)
        .def("clone", &factorama::Variable::clone);

    py::class_<factorama::ResidualKernel, std::shared_ptr<factorama::ResidualKernel>>(m, "ResidualKernel")
        .def("weight", &factorama::ResidualKernel::weight)
        .def("cost", &factorama::ResidualKernel::cost);

    py::class_<factorama::HuberKernel, std::shared_ptr<factorama::HuberKernel>, factorama::ResidualKernel>(
        m, "HuberKernel")
        .def(py::init<double>(), py::arg("delta"))
        .def("delta", &factorama::HuberKernel::delta);

    py::class_<factorama::Factor, std::shared_ptr<factorama::Factor>>(m, "Factor")
        .def("id", &factorama::Factor::id)
        .def("residual_size", &factorama::Factor::residual_size)
        .def("compute_residual", py::overload_cast<>(&factorama::Factor::compute_residual, py::const_))
        .def("set_kernel", &factorama::Factor::set_kernel, py::arg("kernel"))
        .def("kernel", &factorama::Factor::kernel)
        .def("set_enabled", &factorama::Factor::set_enabled, py::arg("enabled"))
        .def("is_enabled", &factorama::Factor::is_enabled)
        .def("set_sigma", &factorama::Factor::set_sigma, py::arg("sigma"))
        .def("set_sigmas", &factorama::Factor::set_sigmas, py::arg("sigmas"))
        .def("set_covariance", &factorama::Factor::set_covariance, py::arg("covariance"))
        .def("set_information", &factorama::Factor::set_information, py::arg("information"))
        .def("set_sqrt_information", &factorama::Factor::set_sqrt_information, py::arg("sqrt_info"))
        .def("has_matrix_weight", &factorama::Factor::has_matrix_weight)
        .def("variables", &factorama::Factor::variables)
        .def("name", &factorama::Factor::name)
        .def("type", &factorama::Factor::type)
        .def("type_name", &factorama::Factor::type_name);

    // Bind concrete variable classes
    py::class_<factorama::PoseVariable, std::shared_ptr<factorama::PoseVariable>, factorama::Variable>(m, "PoseVariable")
        .def(py::init<int, const Eigen::Matrix<double, 6, 1>&>(),
             "Create a PoseVariable with SE(3) pose",
             py::arg("id"), py::arg("pose_CW_init"))
        .def(py::init<int, const Eigen::Vector3d&, const Eigen::Matrix3d&>(),
             "Create a PoseVariable with position and rotation matrix",
             py::arg("id"), py::arg("pos_W"), py::arg("dcm_CW"))
        .def("pos_W", &factorama::PoseVariable::pos_W)
        .def("rot_CW", &factorama::PoseVariable::rot_CW)
        .def("dcm_CW", &factorama::PoseVariable::dcm_CW);

    py::class_<factorama::SimilarityTransformVariable, std::shared_ptr<factorama::SimilarityTransformVariable>, factorama::Variable>(m, "SimilarityTransformVariable")
        .def(py::init<int, const Eigen::Matrix<double, 7, 1>&>(),
             "Create a SimilarityTransformVariable from [tx, ty, tz, rx, ry, rz, log_scale]",
             py::arg("id"), py::arg("vec_init"))
        .def(py::init<int, const Eigen::Vector3d&, const Eigen::Matrix3d&, double>(),
             "Create a SimilarityTransformVariable from translation, DCM (B->A), and positive scale",
             py::arg("id"), py::arg("translation"), py::arg("dcm_AB"), py::arg("scale") = 1.0)
        .def("translation", &factorama::SimilarityTransformVariable::translation)
        .def("rot_AB", &factorama::SimilarityTransformVariable::rot_AB)
        .def("dcm_AB", &factorama::SimilarityTransformVariable::dcm_AB)
        .def("rotation", &factorama::SimilarityTransformVariable::rotation)
        .def("scale", &factorama::SimilarityTransformVariable::scale)
        .def("log_scale", &factorama::SimilarityTransformVariable::log_scale)
        .def("apply", &factorama::SimilarityTransformVariable::apply, py::arg("p_B"))
        .def("set_translation", &factorama::SimilarityTransformVariable::set_translation)
        .def("set_dcm_AB", &factorama::SimilarityTransformVariable::set_dcm_AB)
        .def("set_scale", &factorama::SimilarityTransformVariable::set_scale)
        .def("set_log_scale", &factorama::SimilarityTransformVariable::set_log_scale);

    py::class_<factorama::PositionVariable, std::shared_ptr<factorama::PositionVariable>, factorama::Variable>(m, "PositionVariable")
        .def(py::init<int, const Eigen::Vector3d&>(),
             "Create a PositionVariable with 3D position",
             py::arg("id"), py::arg("pos_W_init"))
        .def("pos_W", &factorama::PositionVariable::pos_W);

    py::class_<factorama::GenericVariable, std::shared_ptr<factorama::GenericVariable>, factorama::Variable>(m, "GenericVariable")
        .def(py::init<int, const Eigen::VectorXd&>(),
             "Create a GenericVariable with arbitrary dimension",
             py::arg("id"), py::arg("initial_value"));

    py::class_<factorama::RotationVariable, std::shared_ptr<factorama::RotationVariable>, factorama::Variable>(m, "RotationVariable")
        .def(py::init<int, const Eigen::Matrix3d&>(),
             "Create a RotationVariable with DCM",
             py::arg("id"), py::arg("dcm_AB"))
        .def("dcm_AB", &factorama::RotationVariable::dcm_AB, py::return_value_policy::reference)
        .def("rotation", &factorama::RotationVariable::rotation, py::return_value_policy::reference);

    py::class_<factorama::InverseRangeVariable, std::shared_ptr<factorama::InverseRangeVariable>, factorama::Variable>(m, "InverseRangeVariable")
        .def(py::init<int, const Eigen::Vector3d&, const Eigen::Vector3d&, double>(),
             "Create an InverseRangeVariable",
             py::arg("id"), py::arg("origin_pos_W"), py::arg("bearing_W"), py::arg("initial_range"))
        .def("pos_W", &factorama::InverseRangeVariable::pos_W)
        .def("origin_pos_W", &factorama::InverseRangeVariable::origin_pos_W, py::return_value_policy::reference)
        .def("bearing_W", &factorama::InverseRangeVariable::bearing_W, py::return_value_policy::reference)
        .def("inverse_range", &factorama::InverseRangeVariable::inverse_range)
        .def_readwrite("minimum_inverse_range", &factorama::InverseRangeVariable::minimum_inverse_range_)
        .def_readwrite("maximum_inverse_range", &factorama::InverseRangeVariable::maximum_inverse_range_);

    py::class_<factorama::PlaneVariable, std::shared_ptr<factorama::PlaneVariable>, factorama::Variable>(m, "PlaneVariable")
        .def(py::init<int, const Eigen::Vector3d&, double>(),
             "Create a PlaneVariable with normal vector and distance",
             py::arg("id"), py::arg("normal_vector"), py::arg("distance"))
        .def("unit_vector", &factorama::PlaneVariable::unit_vector, py::return_value_policy::reference)
        .def("distance_from_origin", &factorama::PlaneVariable::distance_from_origin)
        .def("distance_from_point", &factorama::PlaneVariable::distance_from_point);

    py::class_<factorama::Pose2DVariable, std::shared_ptr<factorama::Pose2DVariable>, factorama::Variable>(m, "Pose2DVariable")
        .def(py::init<int, const Eigen::Vector3d&>(),
             "Create a Pose2DVariable with 2D pose [x, y, theta]",
             py::arg("id"), py::arg("pose_2d"))
        .def("pos_2d", &factorama::Pose2DVariable::pos_2d)
        .def("theta", &factorama::Pose2DVariable::theta)
        .def("dcm_2d", &factorama::Pose2DVariable::dcm_2d)
        .def("set_pos_2d", &factorama::Pose2DVariable::set_pos_2d)
        .def("set_theta", &factorama::Pose2DVariable::set_theta);

    // Bind factor classes (keep_alive ties referenced Python Variable objects to the Factor's lifetime)
    py::class_<factorama::BearingObservationFactor, std::shared_ptr<factorama::BearingObservationFactor>, factorama::Factor>(m, "BearingObservationFactor")
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::PositionVariable>,
                      const Eigen::Vector3d&, double>(),
             "Create a BearingObservationFactor",
             py::arg("id"), py::arg("pose_var"), py::arg("landmark_var"),
             py::arg("bearing_C_observed"), py::arg("angle_sigma") = 1.0)
        .def("bearing_C_obs", &factorama::BearingObservationFactor::bearing_C_obs);

    py::class_<factorama::GenericPriorFactor, 
               std::shared_ptr<factorama::GenericPriorFactor>, 
               factorama::Factor>(m, "GenericPriorFactor")
        .def(py::init<int, std::shared_ptr<factorama::Variable>, const Eigen::VectorXd&, double>(),
             "Create a GenericPriorFactor",
             py::arg("id"), py::arg("variable"), py::arg("prior_value"), py::arg("sigma") = 1.0);

    py::class_<factorama::InverseRangeBearingFactor, std::shared_ptr<factorama::InverseRangeBearingFactor>, factorama::Factor>(m, "InverseRangeBearingFactor")
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::InverseRangeVariable>, 
                      const Eigen::Vector3d&, double>(),
             "Create an InverseRangeBearingFactor",
             py::arg("id"), py::arg("pose_var"), py::arg("inverse_range_var"), 
             py::arg("bearing_C_observed"), py::arg("angle_sigma") = 1.0)
        .def("bearing_C_obs", &factorama::InverseRangeBearingFactor::bearing_C_obs, py::return_value_policy::reference);

    py::class_<factorama::GenericBetweenFactor, std::shared_ptr<factorama::GenericBetweenFactor>, factorama::Factor>(m, "GenericBetweenFactor")
        .def(py::init<int, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::Variable>, double>(),
             "Create a GenericBetweenFactor",
             py::arg("id"), py::arg("var_a"), py::arg("var_b"), py::arg("measured_diff"), py::arg("sigma") = 1.0);

    py::class_<factorama::LinearVelocityFactor, std::shared_ptr<factorama::LinearVelocityFactor>, factorama::Factor>(m, "LinearVelocityFactor")
        .def(py::init<int, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::Variable>, double, double, int>(),
             "Create a LinearVelocityFactor",
             py::arg("id"), py::arg("var_1"), py::arg("var_2"), py::arg("velocity_variable"),
             py::arg("dt"), py::arg("sigma") = 1.0, py::arg("initial_index") = 0);

    py::class_<factorama::TrapezoidalIntegrationFactor, std::shared_ptr<factorama::TrapezoidalIntegrationFactor>, factorama::Factor>(m, "TrapezoidalIntegrationFactor")
        .def(py::init<int, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::Variable>, double, double, int>(),
             "Create a TrapezoidalIntegrationFactor",
             py::arg("id"), py::arg("var_1"), py::arg("var_2"), py::arg("vel_1"), py::arg("vel_2"),
             py::arg("dt"), py::arg("sigma") = 1.0, py::arg("initial_index") = 0)
        .def("dt", &factorama::TrapezoidalIntegrationFactor::dt)
        .def("initial_index", &factorama::TrapezoidalIntegrationFactor::initial_index);

    py::class_<factorama::ImuNoiseParams>(m, "ImuNoiseParams")
        .def(py::init<>())
        .def_readwrite("gyro_noise_density", &factorama::ImuNoiseParams::gyro_noise_density)
        .def_readwrite("accel_noise_density", &factorama::ImuNoiseParams::accel_noise_density)
        .def_readwrite("integration_sigma", &factorama::ImuNoiseParams::integration_sigma)
        .def_readwrite("gravity_W", &factorama::ImuNoiseParams::gravity_W);

    py::class_<factorama::ImuPredictedState>(m, "ImuPredictedState")
        .def(py::init<>())
        .def_readwrite("pos_W", &factorama::ImuPredictedState::pos_W)
        .def_readwrite("dcm_BW", &factorama::ImuPredictedState::dcm_BW)
        .def_readwrite("vel_W", &factorama::ImuPredictedState::vel_W);

    py::class_<factorama::ImuPreintegrator>(m, "ImuPreintegrator")
        .def(py::init<const factorama::ImuNoiseParams&, const Eigen::Vector3d&, const Eigen::Vector3d&>(),
             py::arg("params") = factorama::ImuNoiseParams{},
             py::arg("accel_bias_init") = Eigen::Vector3d::Zero(),
             py::arg("gyro_bias_init") = Eigen::Vector3d::Zero())
        .def("reset", &factorama::ImuPreintegrator::reset,
             py::arg("accel_bias_init"), py::arg("gyro_bias_init"))
        .def("integrate", &factorama::ImuPreintegrator::integrate,
             py::arg("accel_B_meas"), py::arg("gyro_B_meas"), py::arg("dt"))
        .def("corrected_delta_R", &factorama::ImuPreintegrator::corrected_delta_R, py::arg("gyro_bias"))
        .def("corrected_delta_v", &factorama::ImuPreintegrator::corrected_delta_v,
             py::arg("accel_bias"), py::arg("gyro_bias"))
        .def("corrected_delta_p", &factorama::ImuPreintegrator::corrected_delta_p,
             py::arg("accel_bias"), py::arg("gyro_bias"))
        .def("predict",
             py::overload_cast<const factorama::PoseVariable&, const Eigen::Vector3d&, const Eigen::Vector3d&, const Eigen::Vector3d&>(
                 &factorama::ImuPreintegrator::predict, py::const_),
             py::arg("pose_i"), py::arg("vel_i_W"), py::arg("accel_bias"), py::arg("gyro_bias"))
        .def("delta_R", &factorama::ImuPreintegrator::delta_R)
        .def("delta_v", &factorama::ImuPreintegrator::delta_v)
        .def("delta_p", &factorama::ImuPreintegrator::delta_p)
        .def("total_dt", &factorama::ImuPreintegrator::total_dt)
        .def("num_samples", &factorama::ImuPreintegrator::num_samples)
        .def("covariance", &factorama::ImuPreintegrator::covariance);

    py::class_<factorama::ImuPreintegrationFactor, std::shared_ptr<factorama::ImuPreintegrationFactor>, factorama::Factor>(m, "ImuPreintegrationFactor")
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::Variable>,
                      std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::Variable>,
                      std::shared_ptr<factorama::Variable>, const factorama::ImuPreintegrator&>(),
             "Create an ImuPreintegrationFactor",
             py::arg("id"), py::arg("pose_i"), py::arg("vel_i"),
             py::arg("pose_j"), py::arg("vel_j"), py::arg("bias_i"),
             py::arg("preintegrator"))
        .def("dt", &factorama::ImuPreintegrationFactor::dt)
        .def("preintegrator", &factorama::ImuPreintegrationFactor::preintegrator, py::return_value_policy::reference_internal);

    py::class_<factorama::LinearDifferenceFactor, std::shared_ptr<factorama::LinearDifferenceFactor>, factorama::Factor>(m, "LinearDifferenceFactor")
        .def(py::init<int, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::Variable>, const Eigen::VectorXd&, double, int>(),
             "Create a LinearDifferenceFactor with expected delta",
             py::arg("id"), py::arg("var_1"), py::arg("var_2"), py::arg("expected_delta"),
             py::arg("sigma") = 1.0, py::arg("initial_index") = 0)
        .def(py::init<int, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::Variable>, double, int, int>(),
             "Create a zero-delta LinearDifferenceFactor",
             py::arg("id"), py::arg("var_1"), py::arg("var_2"),
             py::arg("sigma") = 1.0, py::arg("initial_index") = 0, py::arg("dim") = -1)
        .def("expected_delta", &factorama::LinearDifferenceFactor::expected_delta)
        .def("initial_index", &factorama::LinearDifferenceFactor::initial_index);

    py::class_<factorama::OrientationBetweenFactor, std::shared_ptr<factorama::OrientationBetweenFactor>, factorama::Factor>(m, "OrientationBetweenFactor")
        .def(py::init<int, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::Variable>, const Eigen::Matrix3d&, double>(),
             "Create an OrientationBetweenFactor for PoseVariable or RotationVariable",
             py::arg("id"), py::arg("var_1"), py::arg("var_2"),
             py::arg("dcm_21_expected") = Eigen::Matrix3d::Identity(),
             py::arg("angle_sigma") = 1.0)
        .def("dcm_21_expected", &factorama::OrientationBetweenFactor::dcm_21_expected);

    py::class_<factorama::PosePositionPriorFactor, std::shared_ptr<factorama::PosePositionPriorFactor>, factorama::Factor>(m, "PosePositionPriorFactor")
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, const Eigen::Vector3d&, double>(),
             "Create a PosePositionPriorFactor",
             py::arg("id"), py::arg("pose"), py::arg("pos_prior"), py::arg("sigma") = 1.0);

    py::class_<factorama::PoseOrientationPriorFactor, std::shared_ptr<factorama::PoseOrientationPriorFactor>, factorama::Factor>(m, "PoseOrientationPriorFactor")
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, const Eigen::Matrix3d&, double>(),
             "Create a PoseOrientationPriorFactor",
             py::arg("id"), py::arg("pose"), py::arg("rotvec_prior"), py::arg("sigma") = 1.0);

    py::class_<factorama::PosePositionBetweenFactor, std::shared_ptr<factorama::PosePositionBetweenFactor>, factorama::Factor>(m, "PosePositionBetweenFactor")
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::Variable>, double, bool>(),
             "Create a PosePositionBetweenFactor",
             py::arg("id"), py::arg("pose_a"), py::arg("pose_b"), py::arg("measured_diff"),
             py::arg("sigma") = 1.0, py::arg("local_frame") = false);

    py::class_<factorama::PoseOrientationBetweenFactor, std::shared_ptr<factorama::PoseOrientationBetweenFactor>, factorama::Factor>(m, "PoseOrientationBetweenFactor")
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::RotationVariable>, double>(),
             "Create a PoseOrientationBetweenFactor",
             py::arg("id"), py::arg("pose1"), py::arg("pose2"), py::arg("calibration_rotation_12"), py::arg("angle_sigma") = 1.0);

    py::class_<factorama::RotationPriorFactor, std::shared_ptr<factorama::RotationPriorFactor>, factorama::Factor>(m, "RotationPriorFactor")
        .def(py::init<int, std::shared_ptr<factorama::RotationVariable>, const Eigen::Matrix3d&, double>(),
             "Create a RotationPriorFactor",
             py::arg("id"), py::arg("rotation"), py::arg("dcm_AB_prior"), py::arg("sigma") = 1.0);

    py::class_<factorama::BearingProjectionFactor2D, std::shared_ptr<factorama::BearingProjectionFactor2D>, factorama::Factor>(m, "BearingProjectionFactor2D")
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::PositionVariable>, const Eigen::Vector3d&, double, double>(),
             "Create a BearingProjectionFactor2D",
             py::arg("id"), py::arg("pose"), py::arg("landmark"), py::arg("bearing_C_observed"),
             py::arg("sigma") = 1.0, py::arg("along_tolerance_epsilon") = 1e-6);

    py::class_<factorama::PlaneFactor, std::shared_ptr<factorama::PlaneFactor>, factorama::Factor>(m, "PlaneFactor")
        .def(py::init<int, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::PlaneVariable>, double>(),
             "Create a PlaneFactor",
             py::arg("id"), py::arg("point_var"), py::arg("plane_var"), py::arg("sigma") = 1.0)
        .def(py::init<int, std::shared_ptr<factorama::Variable>, std::shared_ptr<factorama::PlaneVariable>, double, bool, double, const Eigen::Vector3d&>(),
             "Create a PlaneFactor with distance scaling",
             py::arg("id"), py::arg("point_var"), py::arg("plane_var"), py::arg("sigma"),
             py::arg("do_distance_scaling"), py::arg("dist_scaling_r0"), py::arg("dist_scaling_p0"));

    py::class_<factorama::PlanePriorFactor, std::shared_ptr<factorama::PlanePriorFactor>, factorama::Factor>(m, "PlanePriorFactor")
        .def(py::init<int, std::shared_ptr<factorama::PlaneVariable>, const Eigen::Vector3d&, double, double, double>(),
             "Create a PlanePriorFactor",
             py::arg("id"), py::arg("plane"), py::arg("normal_prior"), py::arg("distance_prior"),
             py::arg("normal_sigma") = 1.0, py::arg("distance_sigma") = 1.0);

    py::class_<factorama::BearingObservationFactor2D, std::shared_ptr<factorama::BearingObservationFactor2D>, factorama::Factor>(m, "BearingObservationFactor2D")
        .def(py::init<int, std::shared_ptr<factorama::Pose2DVariable>, std::shared_ptr<factorama::Variable>, double, double>(),
             "Create a BearingObservationFactor2D",
             py::arg("id"), py::arg("pose_var"), py::arg("landmark_var"),
             py::arg("bearing_angle_obs"), py::arg("angle_sigma") = 1.0)
        .def("bearing_angle_obs", &factorama::BearingObservationFactor2D::bearing_angle_obs);

    py::class_<factorama::RangeBearingFactor2D, std::shared_ptr<factorama::RangeBearingFactor2D>, factorama::Factor>(m, "RangeBearingFactor2D")
        .def(py::init<int, std::shared_ptr<factorama::Pose2DVariable>, std::shared_ptr<factorama::Variable>, double, double, double, double>(),
             "Create a RangeBearingFactor2D",
             py::arg("id"), py::arg("pose_var"), py::arg("landmark_var"),
             py::arg("range_obs"), py::arg("bearing_angle_obs"),
             py::arg("range_sigma") = 1.0, py::arg("bearing_sigma") = 1.0)
        .def("range_obs", &factorama::RangeBearingFactor2D::range_obs)
        .def("bearing_angle_obs", &factorama::RangeBearingFactor2D::bearing_angle_obs);

    py::class_<factorama::Pose2DPriorFactor, std::shared_ptr<factorama::Pose2DPriorFactor>, factorama::Factor>(m, "Pose2DPriorFactor")
        .def(py::init<int, std::shared_ptr<factorama::Pose2DVariable>, const Eigen::Vector3d&, double, double>(),
             "Create a Pose2DPriorFactor",
             py::arg("id"), py::arg("pose_var"), py::arg("pose_prior"),
             py::arg("position_sigma"), py::arg("angle_sigma"));

    py::class_<factorama::Pose2DBetweenFactor, std::shared_ptr<factorama::Pose2DBetweenFactor>, factorama::Factor>(m, "Pose2DBetweenFactor")
        .def(py::init<int, std::shared_ptr<factorama::Pose2DVariable>, std::shared_ptr<factorama::Pose2DVariable>, std::shared_ptr<factorama::Variable>, double, double, bool>(),
             "Create a Pose2DBetweenFactor",
             py::arg("id"), py::arg("pose_a"), py::arg("pose_b"), py::arg("measured_between_variable"),
             py::arg("position_sigma"), py::arg("angle_sigma"), py::arg("local_frame") = false);

    py::class_<factorama::PosePriorFactor, std::shared_ptr<factorama::PosePriorFactor>, factorama::Factor>(m, "PosePriorFactor")
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, const Eigen::Vector3d&, const Eigen::Matrix3d&, double, double>(),
             "Create a combined 6-DOF PosePriorFactor",
             py::arg("id"), py::arg("pose"), py::arg("pos_prior"), py::arg("dcm_CW_prior"),
             py::arg("position_sigma") = 1.0, py::arg("angle_sigma") = 1.0)
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, const Eigen::Matrix<double, 6, 1>&, double, double>(),
             "Create a combined 6-DOF PosePriorFactor from 6D vector",
             py::arg("id"), py::arg("pose"), py::arg("pose_CW_prior"),
             py::arg("position_sigma") = 1.0, py::arg("angle_sigma") = 1.0);

    py::class_<factorama::PoseBetweenFactor, std::shared_ptr<factorama::PoseBetweenFactor>, factorama::Factor>(m, "PoseBetweenFactor")
        .def(py::init<int, std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::PoseVariable>, std::shared_ptr<factorama::PoseVariable>, double, double, bool>(),
             "Create a combined 6-DOF PoseBetweenFactor",
             py::arg("id"), py::arg("pose_a"), py::arg("pose_b"), py::arg("measured_between"),
             py::arg("position_sigma") = 1.0, py::arg("angle_sigma") = 1.0, py::arg("local_frame") = false);

    py::enum_<factorama::CoordinateTransformType>(m, "CoordinateTransformType")
        .value("PositionOnly", factorama::CoordinateTransformType::PositionOnly)
        .value("RotationOnly", factorama::CoordinateTransformType::RotationOnly)
        .value("PositionAndRotation", factorama::CoordinateTransformType::PositionAndRotation);

    py::class_<factorama::CoordinateTransformFactor, std::shared_ptr<factorama::CoordinateTransformFactor>, factorama::Factor>(m, "CoordinateTransformFactor")
        .def(py::init<int, std::shared_ptr<factorama::SimilarityTransformVariable>, std::shared_ptr<factorama::Variable>,
                      std::shared_ptr<factorama::Variable>, double, factorama::CoordinateTransformType, double>(),
             "Create a CoordinateTransformFactor with a SimilarityTransformVariable",
             py::arg("id"), py::arg("transform_AB"), py::arg("var_A"), py::arg("var_B"),
             py::arg("position_sigma") = 1.0,
             py::arg("transform_type") = factorama::CoordinateTransformType::PositionOnly,
             py::arg("angle_sigma") = -1.0)
        .def(py::init<int, std::shared_ptr<factorama::RotationVariable>, std::shared_ptr<factorama::Variable>,
                      std::shared_ptr<factorama::Variable>, double>(),
             "Create a RotationOnly CoordinateTransformFactor with a RotationVariable",
             py::arg("id"), py::arg("rot_AB"), py::arg("var_A"), py::arg("var_B"),
             py::arg("angle_sigma") = 1.0)
        .def("transform_type", &factorama::CoordinateTransformFactor::transform_type);

    py::class_<factorama::MarginalizationPriorFactor, std::shared_ptr<factorama::MarginalizationPriorFactor>, factorama::Factor>(m, "MarginalizationPriorFactor")
        .def(py::init<int, std::vector<std::shared_ptr<factorama::Variable>>,
                      std::vector<std::shared_ptr<factorama::Variable>>, Eigen::MatrixXd, Eigen::VectorXd>(),
             "Create a MarginalizationPriorFactor from boundary variables, linearization points, J_0, and e_0",
             py::arg("id"), py::arg("boundary_variables"), py::arg("linearization_points"),
             py::arg("J_0"), py::arg("e_0"))
        .def("sqrt_jacobian", &factorama::MarginalizationPriorFactor::sqrt_jacobian)
        .def("baseline_residual", &factorama::MarginalizationPriorFactor::baseline_residual)
        .def("linearization_points", &factorama::MarginalizationPriorFactor::linearization_points)
        .def("information_matrix", &factorama::MarginalizationPriorFactor::information_matrix);

    // Optimizer enums and settings
    py::enum_<factorama::OptimizerMethod>(m, "OptimizerMethod")
        .value("GaussNewton", factorama::OptimizerMethod::GaussNewton)
        .value("LevenbergMarquardt", factorama::OptimizerMethod::LevenbergMarquardt);

    py::enum_<factorama::LinearSolverType>(m, "LinearSolverType")
        .value("SparseLDLT", factorama::LinearSolverType::SparseLDLT)
        .value("SchurComplement", factorama::LinearSolverType::SchurComplement);

    py::enum_<factorama::OptimizerStatus>(m, "OptimizerStatus")
        .value("SUCCESS", factorama::OptimizerStatus::SUCCESS)
        .value("RUNNING", factorama::OptimizerStatus::RUNNING)
        .value("SINGULAR_HESSIAN", factorama::OptimizerStatus::SINGULAR_HESSIAN)
        .value("ILL_CONDITIONED", factorama::OptimizerStatus::ILL_CONDITIONED)
        .value("DIVERGED", factorama::OptimizerStatus::DIVERGED)
        .value("FAILED", factorama::OptimizerStatus::FAILED)
        .value("STOPPED", factorama::OptimizerStatus::STOPPED);

    py::class_<factorama::OptimizerSettings>(m, "OptimizerSettings")
        .def(py::init<>())
        .def_readwrite("method", &factorama::OptimizerSettings::method)
        .def_readwrite("linear_solver", &factorama::OptimizerSettings::linear_solver)
        .def_readwrite("max_num_iterations", &factorama::OptimizerSettings::max_num_iterations)
        .def_readwrite("step_tolerance", &factorama::OptimizerSettings::step_tolerance)
        .def_readwrite("residual_tolerance", &factorama::OptimizerSettings::residual_tolerance)
        .def_readwrite("gradient_tolerance", &factorama::OptimizerSettings::gradient_tolerance)
        .def_readwrite("initial_lambda", &factorama::OptimizerSettings::initial_lambda)
        .def_readwrite("max_lambda", &factorama::OptimizerSettings::max_lambda)
        .def_readwrite("lambda_up_factor", &factorama::OptimizerSettings::lambda_up_factor)
        .def_readwrite("lambda_down_factor", &factorama::OptimizerSettings::lambda_down_factor)
        .def_readwrite("learning_rate", &factorama::OptimizerSettings::learning_rate)
        .def_readwrite("verbose", &factorama::OptimizerSettings::verbose)
        .def_readwrite("check_rank_deficiency", &factorama::OptimizerSettings::check_rank_deficiency)
        .def_readwrite("num_threads", &factorama::OptimizerSettings::num_threads);

    py::class_<factorama::OptimizerStats>(m, "OptimizerStats")
        .def(py::init<>())
        .def_readwrite("valid", &factorama::OptimizerStats::valid)
        .def_readwrite("status", &factorama::OptimizerStats::status)
        .def_readwrite("chi2", &factorama::OptimizerStats::chi2)
        .def_readwrite("delta_norm", &factorama::OptimizerStats::delta_norm)
        .def_readwrite("residual_norm", &factorama::OptimizerStats::residual_norm)
        .def_readwrite("current_iteration", &factorama::OptimizerStats::current_iteration)
        .def_readwrite("rank", &factorama::OptimizerStats::rank)
        .def_readwrite("damping_parameter", &factorama::OptimizerStats::damping_parameter);

    py::class_<factorama::SchurTimings>(m, "SchurTimings")
        .def(py::init<>())
        .def_readonly("valid", &factorama::SchurTimings::valid)
        .def_readonly("prepare_s", &factorama::SchurTimings::prepare_s)
        .def_readonly("assemble_s", &factorama::SchurTimings::assemble_s)
        .def_readonly("eliminate_s", &factorama::SchurTimings::eliminate_s)
        .def_readonly("reduced_solve_s", &factorama::SchurTimings::reduced_solve_s)
        .def_readonly("backsub_s", &factorama::SchurTimings::backsub_s)
        .def_readonly("solve_calls", &factorama::SchurTimings::solve_calls);

    py::class_<factorama::OptimizerTimings>(m, "OptimizerTimings")
        .def(py::init<>())
        .def_readonly("total_s", &factorama::OptimizerTimings::total_s)
        .def_readonly("residual_s", &factorama::OptimizerTimings::residual_s)
        .def_readonly("jacobian_s", &factorama::OptimizerTimings::jacobian_s)
        .def_readonly("hessian_s", &factorama::OptimizerTimings::hessian_s)
        .def_readonly("solve_s", &factorama::OptimizerTimings::solve_s)
        .def_readonly("update_vars_s", &factorama::OptimizerTimings::update_vars_s)
        .def_readonly("schur", &factorama::OptimizerTimings::schur);

    // Bind main classes
    m.attr("AUTO_ID") = factorama::AUTO_ID;

    py::class_<factorama::FactorGraph, std::shared_ptr<factorama::FactorGraph>>(m, "FactorGraph")
        .def(py::init<>())
        .def("add_variable", &factorama::FactorGraph::add_variable)
        .def("add_factor", &factorama::FactorGraph::add_factor)
        .def("emplace_variable",
             [](factorama::FactorGraph& self, py::object var_cls, py::args args, py::kwargs kwargs) {
                 py::object var = var_cls(factorama::AUTO_ID, *args, **kwargs);
                 self.add_variable(var.cast<std::shared_ptr<factorama::Variable>>());
                 return var;
             },
             "Construct a Variable with AUTO_ID, add it to the graph, and return it")
        .def("emplace_factor",
             [](factorama::FactorGraph& self, py::object factor_cls, py::args args, py::kwargs kwargs) {
                 py::object factor = factor_cls(factorama::AUTO_ID, *args, **kwargs);
                 self.add_factor(factor.cast<std::shared_ptr<factorama::Factor>>());
                 return factor;
             },
             "Construct a Factor with AUTO_ID, add it to the graph, and return it")
        .def("remove_variable", &factorama::FactorGraph::remove_variable,
             "Remove a variable; fails if any factor still uses it", py::arg("id"))
        .def("force_remove_variable", &factorama::FactorGraph::force_remove_variable,
             "Remove a variable and every factor that references it", py::arg("id"))
        .def("marginalize_variables", &factorama::FactorGraph::marginalize_variables,
             "Marginalize variables out of the graph using a Schur-complement prior factor",
             py::arg("variable_ids"), py::arg("rank_tolerance") = 1e-9)
        .def("remove_factor", &factorama::FactorGraph::remove_factor,
             "Remove a factor", py::arg("id"))
        .def("finalize_structure", &factorama::FactorGraph::finalize_structure)
        .def("is_structure_finalized", &factorama::FactorGraph::is_structure_finalized)
        .def("compute_full_residual_vector",
             py::overload_cast<>(&factorama::FactorGraph::compute_full_residual_vector),
             py::return_value_policy::reference)
        .def("compute_full_jacobian_matrix", &factorama::FactorGraph::compute_full_jacobian_matrix,
             py::return_value_policy::reference)
        .def("compute_sparse_jacobian_matrix",
             py::overload_cast<>(&factorama::FactorGraph::compute_sparse_jacobian_matrix),
             py::return_value_policy::reference)
        .def("compute_full_jacobian_and_residual", &factorama::FactorGraph::compute_full_jacobian_and_residual)
        .def("get_variable", &factorama::FactorGraph::get_variable)
        .def("get_all_variables", &factorama::FactorGraph::get_all_variables)
        .def("get_all_factors", &factorama::FactorGraph::get_all_factors)
        .def("get_factors_for_variable", &factorama::FactorGraph::get_factors_for_variable, py::arg("variable_id"))
        .def("get_variable_vector", &factorama::FactorGraph::get_variable_vector)
        .def("set_variable_values_from_vector", &factorama::FactorGraph::set_variable_values_from_vector)
        .def("apply_increment", &factorama::FactorGraph::apply_increment)
        .def("jacobian", &factorama::FactorGraph::jacobian, py::return_value_policy::reference)
        .def("sparse_jacobian", &factorama::FactorGraph::sparse_jacobian, py::return_value_policy::reference)
        .def("residual", &factorama::FactorGraph::residual, py::return_value_policy::reference)
        .def("jacobian_valid", &factorama::FactorGraph::jacobian_valid)
        .def("residual_valid", &factorama::FactorGraph::residual_valid)
        .def("print_structure",
             [](const factorama::FactorGraph& graph) { graph.print_structure(std::cout); })
        .def("print_variables",
             [](const factorama::FactorGraph& graph) { graph.print_variables(std::cout); })
        .def("print_jacobian_and_residual",
             [](factorama::FactorGraph& graph, bool detailed) {
                 graph.print_jacobian_and_residual(std::cout, detailed);
             },
             py::arg("detailed") = false)
        .def("num_variables", &factorama::FactorGraph::num_variables)
        .def("num_values", &factorama::FactorGraph::num_values)
        .def("num_residuals", &factorama::FactorGraph::num_residuals)
        .def("robust_cost", &factorama::FactorGraph::robust_cost)
        .def("quadratic_cost", &factorama::FactorGraph::quadratic_cost)
        .def("set_verbose", &factorama::FactorGraph::set_verbose)
        .def("detailed_factor_test",
             [](factorama::FactorGraph& graph, double jacobian_tol, bool verbose) {
                 return graph.detailed_factor_test(jacobian_tol, verbose, std::cout);
             },
             py::arg("jacobian_tol"), py::arg("verbose") = false);

    py::class_<factorama::SparseOptimizer>(m, "SparseOptimizer")
        .def(py::init<>())
        .def("setup", &factorama::SparseOptimizer::setup)
        .def("optimize", &factorama::SparseOptimizer::optimize, py::call_guard<py::gil_scoped_release>())
        .def("prepare_to_estimate_covariances", &factorama::SparseOptimizer::prepare_to_estimate_covariances)
        .def("estimate_covariance", [](factorama::SparseOptimizer& self, const std::shared_ptr<factorama::Variable>& variable) {
            bool valid = false;
            auto result = self.estimate_covariance(variable, valid);
            return std::make_tuple(result, valid);
        }, "Estimate covariance matrix for a specific variable, returns (matrix, valid)",
           py::arg("variable"))
        .def("estimate_covariance", [](factorama::SparseOptimizer& self, const std::shared_ptr<factorama::Variable>& var_a, const std::shared_ptr<factorama::Variable>& var_b) {
            bool valid = false;
            auto result = self.estimate_covariance(var_a, var_b, valid);
            return std::make_tuple(result, valid);
        }, "Estimate cross-covariance block Cov(var_a, var_b), returns (matrix, valid)",
           py::arg("var_a"), py::arg("var_b"))
        .def("print_all_covariances",
             [](factorama::SparseOptimizer& optimizer) { optimizer.print_all_covariances(std::cout); })
        .def("settings", &factorama::SparseOptimizer::settings, py::return_value_policy::reference)
        .def("timings", &factorama::SparseOptimizer::timings, py::return_value_policy::reference)
        .def_readwrite("initial_stats", &factorama::SparseOptimizer::initial_stats_)
        .def_readwrite("current_stats", &factorama::SparseOptimizer::current_stats_);

    // Bind kinematics structs and wiring helpers
    py::class_<factorama::KinematicSigmas> ks(m, "KinematicSigmas");
    py::enum_<factorama::KinematicSigmas::Mode>(ks, "Mode")
        .value("AccelNoise", factorama::KinematicSigmas::Mode::AccelNoise)
        .value("PosRandomWalk", factorama::KinematicSigmas::Mode::PosRandomWalk)
        .value("PerStep", factorama::KinematicSigmas::Mode::PerStep);
    ks.def(py::init<>())
        .def_readwrite("mode", &factorama::KinematicSigmas::mode)
        .def_readwrite("sigma_pos", &factorama::KinematicSigmas::sigma_pos)
        .def_readwrite("sigma_vel", &factorama::KinematicSigmas::sigma_vel)
        .def_readwrite("sigma_rot", &factorama::KinematicSigmas::sigma_rot)
        .def_static("from_accel_noise", &factorama::KinematicSigmas::from_accel_noise,
                    py::arg("sigma_accel"), py::arg("sigma_angular_rate") = 0.0)
        .def_static("from_pos_random_walk", &factorama::KinematicSigmas::from_pos_random_walk,
                    py::arg("sigma_pos_rate"), py::arg("sigma_angular_rate") = 0.0)
        .def_static("per_step", &factorama::KinematicSigmas::per_step,
                    py::arg("sigma_pos"), py::arg("sigma_vel") = 0.0, py::arg("sigma_rot") = 0.0);

    py::class_<factorama::PositionKinematicState>(m, "PositionKinematicState")
        .def(py::init<>())
        .def_readwrite("time", &factorama::PositionKinematicState::time)
        .def_readwrite("pos", &factorama::PositionKinematicState::pos)
        .def_readwrite("vel", &factorama::PositionKinematicState::vel)
        .def_readwrite("accel", &factorama::PositionKinematicState::accel)
        .def_static("create", &factorama::PositionKinematicState::create,
                    py::arg("graph"), py::arg("time"), py::arg("pos_init"),
                    py::arg("vel_init") = std::nullopt, py::arg("accel") = std::nullopt)
        .def("predict_pos", &factorama::PositionKinematicState::predict_pos, py::arg("dt"))
        .def("predict_vel", &factorama::PositionKinematicState::predict_vel, py::arg("dt"));

    py::class_<factorama::PoseKinematicState>(m, "PoseKinematicState")
        .def(py::init<>())
        .def_readwrite("time", &factorama::PoseKinematicState::time)
        .def_readwrite("pose", &factorama::PoseKinematicState::pose)
        .def_readwrite("vel", &factorama::PoseKinematicState::vel)
        .def_readwrite("accel", &factorama::PoseKinematicState::accel)
        .def_readwrite("angular_velocity", &factorama::PoseKinematicState::angular_velocity)
        .def_static("create", &factorama::PoseKinematicState::create,
                    py::arg("graph"), py::arg("time"), py::arg("pos_init"), py::arg("dcm_CW_init"),
                    py::arg("vel_init") = std::nullopt, py::arg("accel") = std::nullopt,
                    py::arg("angular_velocity") = std::nullopt)
        .def("predict_pos", &factorama::PoseKinematicState::predict_pos, py::arg("dt"))
        .def("predict_vel", &factorama::PoseKinematicState::predict_vel, py::arg("dt"))
        .def("predict_dcm_CW", &factorama::PoseKinematicState::predict_dcm_CW, py::arg("dt"));

    m.def("connect_kinematics",
          py::overload_cast<factorama::FactorGraph&, const factorama::PositionKinematicState&,
                            const factorama::PositionKinematicState&, const factorama::KinematicSigmas&>(
              &factorama::connect_kinematics),
          "Wire kinematic transition factors between two PositionKinematicStates",
          py::arg("graph"), py::arg("s1"), py::arg("s2"), py::arg("sigmas"));
    m.def("connect_kinematics",
          py::overload_cast<factorama::FactorGraph&, const factorama::PoseKinematicState&,
                            const factorama::PoseKinematicState&, const factorama::KinematicSigmas&>(
              &factorama::connect_kinematics),
          "Wire kinematic transition factors between two PoseKinematicStates",
          py::arg("graph"), py::arg("s1"), py::arg("s2"), py::arg("sigmas"));

    // Bind SO(3) utility functions
    m.def("ExpMapSO3", &factorama::ExpMapSO3,
          "Exponential map from so(3) to SO(3). Converts a rotation vector to a rotation matrix.",
          py::arg("omega"));

    m.def("LogMapSO3", &factorama::LogMapSO3,
          "Logarithm map from SO(3) to so(3). Converts a rotation matrix to a rotation vector.",
          py::arg("R"));
}