"""
Factorama Python bindings - factor graph optimization library
"""
from __future__ import annotations
import numpy
import numpy.typing
import scipy.sparse
import typing
__all__: list[str] = ['AUTO_ID', 'BearingObservationFactor', 'BearingObservationFactor2D', 'BearingProjectionFactor2D', 'CoordinateTransformFactor', 'ImuNoiseParams', 'ImuPredictedState', 'ImuPreintegrationFactor', 'ImuPreintegrator', 'MarginalizationPriorFactor', 'SimilarityTransformVariable', 'PosePriorFactor', 'PoseBetweenFactor', 'CoordinateTransformType', 'ExpMapSO3', 'Factor', 'FactorGraph', 'FactorType', 'GenericBetweenFactor', 'GenericPriorFactor', 'GenericVariable', 'HuberKernel', 'InverseRangeBearingFactor', 'InverseRangeVariable', 'KinematicSigmas', 'LinearDifferenceFactor', 'LinearSolverType', 'LinearVelocityFactor', 'LogMapSO3', 'OptimizerMethod', 'OptimizerSettings', 'OptimizerStats', 'OptimizerStatus', 'OptimizerTimings', 'OrientationBetweenFactor', 'PlaneFactor', 'PlanePriorFactor', 'PlaneVariable', 'Pose2DBetweenFactor', 'Pose2DPriorFactor', 'Pose2DVariable', 'PoseKinematicState', 'PoseOrientationBetweenFactor', 'PoseOrientationPriorFactor', 'PosePositionBetweenFactor', 'PosePositionPriorFactor', 'PoseVariable', 'PositionKinematicState', 'PositionVariable', 'RangeBearingFactor2D', 'ResidualKernel', 'RotationPriorFactor', 'RotationVariable', 'SchurTimings', 'SparseOptimizer', 'TrapezoidalIntegrationFactor', 'Variable', 'VariableType', 'connect_kinematics']
class BearingObservationFactor(Factor):
    def __init__(self, id: typing.SupportsInt, pose_var: PoseVariable, landmark_var: PositionVariable, bearing_C_observed: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], angle_sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a BearingObservationFactor
        """
    def bearing_C_obs(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
class BearingObservationFactor2D(Factor):
    def __init__(self, id: typing.SupportsInt, pose_var: Pose2DVariable, landmark_var: Variable, bearing_angle_obs: typing.SupportsFloat, angle_sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a BearingObservationFactor2D
        """
    def bearing_angle_obs(self) -> float:
        ...
class BearingProjectionFactor2D(Factor):
    def __init__(self, id: typing.SupportsInt, pose: PoseVariable, landmark: PositionVariable, bearing_C_observed: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], sigma: typing.SupportsFloat = 1.0, along_tolerance_epsilon: typing.SupportsFloat = 1e-06) -> None:
        """
        Create a BearingProjectionFactor2D
        """
class CoordinateTransformType:
    PositionAndRotation: typing.ClassVar[CoordinateTransformType]
    PositionOnly: typing.ClassVar[CoordinateTransformType]
    RotationOnly: typing.ClassVar[CoordinateTransformType]
class CoordinateTransformFactor(Factor):
    @typing.overload
    def __init__(self, id: typing.SupportsInt, transform_AB: SimilarityTransformVariable, var_A: Variable, var_B: Variable, position_sigma: typing.SupportsFloat = 1.0, transform_type: CoordinateTransformType = ..., angle_sigma: typing.SupportsFloat = -1.0) -> None:
        ...
    @typing.overload
    def __init__(self, id: typing.SupportsInt, rot_AB: RotationVariable, var_A: Variable, var_B: Variable, angle_sigma: typing.SupportsFloat = 1.0) -> None:
        ...
    def transform_type(self) -> CoordinateTransformType:
        ...
class MarginalizationPriorFactor(Factor):
    def __init__(self, id: typing.SupportsInt, boundary_variables: collections.abc.Sequence[Variable], linearization_points: collections.abc.Sequence[Variable], J_0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"], e_0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"]) -> None:
        ...
    def baseline_residual(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def information_matrix(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        ...
    def linearization_points(self) -> list[Variable]:
        ...
    def sqrt_jacobian(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        ...
class PosePriorFactor(Factor):
    @typing.overload
    def __init__(self, id: typing.SupportsInt, pose: PoseVariable, pos_prior: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], dcm_CW_prior: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 3]"], position_sigma: typing.SupportsFloat = 1.0, angle_sigma: typing.SupportsFloat = 1.0) -> None:
        ...
    @typing.overload
    def __init__(self, id: typing.SupportsInt, pose: PoseVariable, pose_CW_prior: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[6, 1]"], position_sigma: typing.SupportsFloat = 1.0, angle_sigma: typing.SupportsFloat = 1.0) -> None:
        ...
class PoseBetweenFactor(Factor):
    def __init__(self, id: typing.SupportsInt, pose_a: PoseVariable, pose_b: PoseVariable, measured_between: PoseVariable, position_sigma: typing.SupportsFloat = 1.0, angle_sigma: typing.SupportsFloat = 1.0, local_frame: bool = False) -> None:
        ...
class SimilarityTransformVariable(Variable):
    @typing.overload
    def __init__(self, id: typing.SupportsInt, vec_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[7, 1]"]) -> None:
        ...
    @typing.overload
    def __init__(self, id: typing.SupportsInt, translation: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], dcm_AB: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 3]"], scale: typing.SupportsFloat = 1.0) -> None:
        ...
    def apply(self, p_B: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
    def dcm_AB(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 3]"]:
        ...
    def log_scale(self) -> float:
        ...
    def rot_AB(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
    def rotation(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 3]"]:
        ...
    def scale(self) -> float:
        ...
    def set_dcm_AB(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 3]"]) -> None:
        ...
    def set_log_scale(self, arg0: typing.SupportsFloat) -> None:
        ...
    def set_scale(self, arg0: typing.SupportsFloat) -> None:
        ...
    def set_translation(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> None:
        ...
    def translation(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
class Factor:
    def compute_residual(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def id(self) -> int:
        ...
    def is_enabled(self) -> bool:
        ...
    def kernel(self) -> ResidualKernel:
        ...
    def name(self) -> str:
        ...
    def residual_size(self) -> int:
        ...
    def has_matrix_weight(self) -> bool:
        ...
    def set_enabled(self, enabled: bool) -> None:
        ...
    def set_covariance(self, covariance: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"]) -> None:
        ...
    def set_information(self, information: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"]) -> None:
        ...
    def set_kernel(self, kernel: ResidualKernel) -> None:
        ...
    def set_sigma(self, sigma: typing.SupportsFloat) -> None:
        ...
    def set_sigmas(self, sigmas: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"]) -> None:
        ...
    def set_sqrt_information(self, sqrt_info: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"]) -> None:
        ...
    def type(self) -> FactorType:
        ...
    def type_name(self) -> str:
        ...
    def variables(self) -> list[Variable]:
        ...
class FactorGraph:
    def __init__(self) -> None:
        ...
    def add_factor(self, arg0: Factor) -> int:
        ...
    def add_variable(self, arg0: Variable) -> int:
        ...
    def apply_increment(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"]) -> None:
        ...
    def compute_full_jacobian_and_residual(self) -> None:
        ...
    def compute_full_jacobian_matrix(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        ...
    def compute_full_residual_vector(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def compute_sparse_jacobian_matrix(self) -> scipy.sparse.csc_matrix:
        ...
    def detailed_factor_test(self, jacobian_tol: typing.SupportsFloat, verbose: bool = False) -> bool:
        ...
    def emplace_factor(self, arg0: typing.Any, *args, **kwargs) -> typing.Any:
        """
        Construct a Factor with AUTO_ID, add it to the graph, and return it
        """
    def emplace_variable(self, arg0: typing.Any, *args, **kwargs) -> typing.Any:
        """
        Construct a Variable with AUTO_ID, add it to the graph, and return it
        """
    def finalize_structure(self) -> None:
        ...
    def force_remove_variable(self, id: typing.SupportsInt) -> None:
        """
        Remove a variable and every factor that references it
        """
    def marginalize_variables(self, variable_ids: collections.abc.Sequence[typing.SupportsInt], rank_tolerance: typing.SupportsFloat = 1e-09) -> MarginalizationPriorFactor | None:
        ...
    def get_all_factors(self) -> list[Factor]:
        ...
    def get_factors_for_variable(self, variable_id: typing.SupportsInt) -> list[Factor]:
        ...
    def get_all_variables(self) -> list[Variable]:
        ...
    def get_variable(self, arg0: typing.SupportsInt) -> Variable:
        ...
    def get_variable_vector(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def is_structure_finalized(self) -> bool:
        ...
    def jacobian(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        ...
    def jacobian_valid(self) -> bool:
        ...
    def num_residuals(self) -> int:
        ...
    def num_values(self) -> int:
        ...
    def num_variables(self) -> int:
        ...
    def print_jacobian_and_residual(self, detailed: bool = False) -> None:
        ...
    def print_structure(self) -> None:
        ...
    def print_variables(self) -> None:
        ...
    def quadratic_cost(self) -> float:
        ...
    def remove_factor(self, id: typing.SupportsInt) -> None:
        """
        Remove a factor
        """
    def remove_variable(self, id: typing.SupportsInt) -> None:
        """
        Remove a variable; fails if any factor still uses it
        """
    def residual(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def residual_valid(self) -> bool:
        ...
    def robust_cost(self) -> float:
        ...
    def set_variable_values_from_vector(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"]) -> None:
        ...
    def set_verbose(self, arg0: bool) -> None:
        ...
    def sparse_jacobian(self) -> scipy.sparse.csc_matrix:
        ...
class FactorType:
    """
    Members:
    
      none
    
      bearing_observation
    
      inverse_range_bearing
    
      generic_prior
    
      generic_between
    
      pose_position_prior
    
      pose_orientation_prior
    
      pose_position_between
    
      pose_orientation_between
    
      plane_factor
    
      plane_prior
    
      bearing_observation_2d
    
      range_bearing_2d
    
      pose_2d_prior
    
      pose_2d_between
    
      rotation_prior
    
      custom
    """
    __members__: typing.ClassVar[dict[str, FactorType]]  # value = {'none': <FactorType.none: 0>, 'bearing_observation': <FactorType.bearing_observation: 1>, 'inverse_range_bearing': <FactorType.inverse_range_bearing: 2>, 'generic_prior': <FactorType.generic_prior: 3>, 'generic_between': <FactorType.generic_between: 4>, 'pose_position_prior': <FactorType.pose_position_prior: 5>, 'pose_orientation_prior': <FactorType.pose_orientation_prior: 6>, 'pose_position_between': <FactorType.pose_position_between: 7>, 'pose_orientation_between': <FactorType.pose_orientation_between: 8>, 'plane_factor': <FactorType.plane_factor: 9>, 'plane_prior': <FactorType.plane_prior: 10>, 'bearing_observation_2d': <FactorType.bearing_observation_2d: 11>, 'range_bearing_2d': <FactorType.range_bearing_2d: 12>, 'pose_2d_prior': <FactorType.pose_2d_prior: 13>, 'pose_2d_between': <FactorType.pose_2d_between: 14>, 'rotation_prior': <FactorType.rotation_prior: 15>, 'custom': <FactorType.custom: 16>}
    bearing_observation: typing.ClassVar[FactorType]  # value = <FactorType.bearing_observation: 1>
    bearing_observation_2d: typing.ClassVar[FactorType]  # value = <FactorType.bearing_observation_2d: 11>
    custom: typing.ClassVar[FactorType]  # value = <FactorType.custom: 16>
    generic_between: typing.ClassVar[FactorType]  # value = <FactorType.generic_between: 4>
    generic_prior: typing.ClassVar[FactorType]  # value = <FactorType.generic_prior: 3>
    inverse_range_bearing: typing.ClassVar[FactorType]  # value = <FactorType.inverse_range_bearing: 2>
    none: typing.ClassVar[FactorType]  # value = <FactorType.none: 0>
    plane_factor: typing.ClassVar[FactorType]  # value = <FactorType.plane_factor: 9>
    plane_prior: typing.ClassVar[FactorType]  # value = <FactorType.plane_prior: 10>
    pose_2d_between: typing.ClassVar[FactorType]  # value = <FactorType.pose_2d_between: 14>
    pose_2d_prior: typing.ClassVar[FactorType]  # value = <FactorType.pose_2d_prior: 13>
    pose_orientation_between: typing.ClassVar[FactorType]  # value = <FactorType.pose_orientation_between: 8>
    pose_orientation_prior: typing.ClassVar[FactorType]  # value = <FactorType.pose_orientation_prior: 6>
    pose_position_between: typing.ClassVar[FactorType]  # value = <FactorType.pose_position_between: 7>
    pose_position_prior: typing.ClassVar[FactorType]  # value = <FactorType.pose_position_prior: 5>
    range_bearing_2d: typing.ClassVar[FactorType]  # value = <FactorType.range_bearing_2d: 12>
    bearing_projection_2d: typing.ClassVar[FactorType]  # value = <FactorType.bearing_projection_2d: 16>
    coordinate_transform: typing.ClassVar[FactorType]  # value = <FactorType.coordinate_transform: 17>
    linear_difference: typing.ClassVar[FactorType]  # value = <FactorType.linear_difference: 19>
    linear_velocity: typing.ClassVar[FactorType]  # value = <FactorType.linear_velocity: 18>
    orientation_between: typing.ClassVar[FactorType]  # value = <FactorType.orientation_between: 20>
    rotation_prior: typing.ClassVar[FactorType]  # value = <FactorType.rotation_prior: 15>
    imu_preintegration: typing.ClassVar[FactorType]  # value = <FactorType.imu_preintegration: 25>
    marginalization_prior: typing.ClassVar[FactorType]  # value = <FactorType.marginalization_prior: 24>
    pose_between: typing.ClassVar[FactorType]  # value = <FactorType.pose_between: 23>
    pose_prior: typing.ClassVar[FactorType]  # value = <FactorType.pose_prior: 22>
    trapezoidal_integration: typing.ClassVar[FactorType]  # value = <FactorType.trapezoidal_integration: 21>
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GenericBetweenFactor(Factor):
    def __init__(self, id: typing.SupportsInt, var_a: Variable, var_b: Variable, measured_diff: Variable, sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a GenericBetweenFactor
        """
class GenericPriorFactor(Factor):
    def __init__(self, id: typing.SupportsInt, variable: Variable, prior_value: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"], sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a GenericPriorFactor
        """
class GenericVariable(Variable):
    def __init__(self, id: typing.SupportsInt, initial_value: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"]) -> None:
        """
        Create a GenericVariable with arbitrary dimension
        """
class HuberKernel(ResidualKernel):
    def __init__(self, delta: typing.SupportsFloat) -> None:
        ...
    def delta(self) -> float:
        ...
class InverseRangeBearingFactor(Factor):
    def __init__(self, id: typing.SupportsInt, pose_var: PoseVariable, inverse_range_var: InverseRangeVariable, bearing_C_observed: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], angle_sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create an InverseRangeBearingFactor
        """
    def bearing_C_obs(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
class InverseRangeVariable(Variable):
    def __init__(self, id: typing.SupportsInt, origin_pos_W: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], bearing_W: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], initial_range: typing.SupportsFloat) -> None:
        """
        Create an InverseRangeVariable
        """
    def bearing_W(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
    def inverse_range(self) -> float:
        ...
    def origin_pos_W(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
    def pos_W(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
    @property
    def maximum_inverse_range(self) -> float:
        ...
    @maximum_inverse_range.setter
    def maximum_inverse_range(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def minimum_inverse_range(self) -> float:
        ...
    @minimum_inverse_range.setter
    def minimum_inverse_range(self, arg0: typing.SupportsFloat) -> None:
        ...
class KinematicSigmas:
    class Mode:
        """
        Members:
        
          AccelNoise
        
          PosRandomWalk
        
          PerStep
        """
        AccelNoise: typing.ClassVar[KinematicSigmas.Mode]  # value = <Mode.AccelNoise: 0>
        PerStep: typing.ClassVar[KinematicSigmas.Mode]  # value = <Mode.PerStep: 2>
        PosRandomWalk: typing.ClassVar[KinematicSigmas.Mode]  # value = <Mode.PosRandomWalk: 1>
        __members__: typing.ClassVar[dict[str, KinematicSigmas.Mode]]  # value = {'AccelNoise': <Mode.AccelNoise: 0>, 'PosRandomWalk': <Mode.PosRandomWalk: 1>, 'PerStep': <Mode.PerStep: 2>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    mode: KinematicSigmas.Mode
    @staticmethod
    def from_accel_noise(sigma_accel: typing.SupportsFloat, sigma_angular_rate: typing.SupportsFloat = 0.0) -> KinematicSigmas:
        ...
    @staticmethod
    def from_pos_random_walk(sigma_pos_rate: typing.SupportsFloat, sigma_angular_rate: typing.SupportsFloat = 0.0) -> KinematicSigmas:
        ...
    @staticmethod
    def per_step(sigma_pos: typing.SupportsFloat, sigma_vel: typing.SupportsFloat = 0.0, sigma_rot: typing.SupportsFloat = 0.0) -> KinematicSigmas:
        ...
    def __init__(self) -> None:
        ...
    @property
    def sigma_pos(self) -> float:
        ...
    @sigma_pos.setter
    def sigma_pos(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def sigma_rot(self) -> float:
        ...
    @sigma_rot.setter
    def sigma_rot(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def sigma_vel(self) -> float:
        ...
    @sigma_vel.setter
    def sigma_vel(self, arg0: typing.SupportsFloat) -> None:
        ...
class LinearDifferenceFactor(Factor):
    @typing.overload
    def __init__(self, id: typing.SupportsInt, var_1: Variable, var_2: Variable, expected_delta: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"], sigma: typing.SupportsFloat = 1.0, initial_index: typing.SupportsInt = 0) -> None:
        """
        Create a LinearDifferenceFactor with expected delta
        """
    @typing.overload
    def __init__(self, id: typing.SupportsInt, var_1: Variable, var_2: Variable, sigma: typing.SupportsFloat = 1.0, initial_index: typing.SupportsInt = 0, dim: typing.SupportsInt = -1) -> None:
        """
        Create a zero-delta LinearDifferenceFactor
        """
    def expected_delta(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def initial_index(self) -> int:
        ...
class LinearVelocityFactor(Factor):
    def __init__(self, id: typing.SupportsInt, var_1: Variable, var_2: Variable, velocity_variable: Variable, dt: typing.SupportsFloat, sigma: typing.SupportsFloat = 1.0, initial_index: typing.SupportsInt = 0) -> None:
        """
        Create a LinearVelocityFactor
        """
class LinearSolverType:
    """
    Members:

      SparseLDLT

      SchurComplement
    """
    SchurComplement: typing.ClassVar[LinearSolverType]  # value = <LinearSolverType.SchurComplement: 1>
    SparseLDLT: typing.ClassVar[LinearSolverType]  # value = <LinearSolverType.SparseLDLT: 0>
    __members__: typing.ClassVar[dict[str, LinearSolverType]]  # value = {'SparseLDLT': <LinearSolverType.SparseLDLT: 0>, 'SchurComplement': <LinearSolverType.SchurComplement: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class OptimizerMethod:
    """
    Members:
    
      GaussNewton
    
      LevenbergMarquardt
    """
    GaussNewton: typing.ClassVar[OptimizerMethod]  # value = <OptimizerMethod.GaussNewton: 0>
    LevenbergMarquardt: typing.ClassVar[OptimizerMethod]  # value = <OptimizerMethod.LevenbergMarquardt: 1>
    __members__: typing.ClassVar[dict[str, OptimizerMethod]]  # value = {'GaussNewton': <OptimizerMethod.GaussNewton: 0>, 'LevenbergMarquardt': <OptimizerMethod.LevenbergMarquardt: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class OptimizerSettings:
    check_rank_deficiency: bool
    linear_solver: LinearSolverType
    method: OptimizerMethod
    verbose: bool
    def __init__(self) -> None:
        ...
    @property
    def initial_lambda(self) -> float:
        ...
    @initial_lambda.setter
    def initial_lambda(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def lambda_down_factor(self) -> float:
        ...
    @lambda_down_factor.setter
    def lambda_down_factor(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def lambda_up_factor(self) -> float:
        ...
    @lambda_up_factor.setter
    def lambda_up_factor(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def learning_rate(self) -> float:
        ...
    @learning_rate.setter
    def learning_rate(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def max_lambda(self) -> float:
        ...
    @max_lambda.setter
    def max_lambda(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def max_num_iterations(self) -> int:
        ...
    @max_num_iterations.setter
    def max_num_iterations(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def num_threads(self) -> int:
        ...
    @num_threads.setter
    def num_threads(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def residual_tolerance(self) -> float:
        ...
    @residual_tolerance.setter
    def residual_tolerance(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def step_tolerance(self) -> float:
        ...
    @step_tolerance.setter
    def step_tolerance(self, arg0: typing.SupportsFloat) -> None:
        ...
class OptimizerStats:
    status: OptimizerStatus
    valid: bool
    def __init__(self) -> None:
        ...
    @property
    def chi2(self) -> float:
        ...
    @chi2.setter
    def chi2(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def current_iteration(self) -> int:
        ...
    @current_iteration.setter
    def current_iteration(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def damping_parameter(self) -> float:
        ...
    @damping_parameter.setter
    def damping_parameter(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def delta_norm(self) -> float:
        ...
    @delta_norm.setter
    def delta_norm(self, arg0: typing.SupportsFloat) -> None:
        ...
    @property
    def rank(self) -> int:
        ...
    @rank.setter
    def rank(self, arg0: typing.SupportsInt) -> None:
        ...
    @property
    def residual_norm(self) -> float:
        ...
    @residual_norm.setter
    def residual_norm(self, arg0: typing.SupportsFloat) -> None:
        ...
class OptimizerStatus:
    """
    Members:
    
      SUCCESS
    
      RUNNING
    
      SINGULAR_HESSIAN
    
      ILL_CONDITIONED
    
      DIVERGED
    
      FAILED
    """
    DIVERGED: typing.ClassVar[OptimizerStatus]  # value = <OptimizerStatus.DIVERGED: 4>
    FAILED: typing.ClassVar[OptimizerStatus]  # value = <OptimizerStatus.FAILED: 5>
    ILL_CONDITIONED: typing.ClassVar[OptimizerStatus]  # value = <OptimizerStatus.ILL_CONDITIONED: 3>
    RUNNING: typing.ClassVar[OptimizerStatus]  # value = <OptimizerStatus.RUNNING: 1>
    SINGULAR_HESSIAN: typing.ClassVar[OptimizerStatus]  # value = <OptimizerStatus.SINGULAR_HESSIAN: 2>
    STOPPED: typing.ClassVar[OptimizerStatus]  # value = <OptimizerStatus.STOPPED: 6>
    SUCCESS: typing.ClassVar[OptimizerStatus]  # value = <OptimizerStatus.SUCCESS: 0>
    __members__: typing.ClassVar[dict[str, OptimizerStatus]]  # value = {'SUCCESS': <OptimizerStatus.SUCCESS: 0>, 'RUNNING': <OptimizerStatus.RUNNING: 1>, 'SINGULAR_HESSIAN': <OptimizerStatus.SINGULAR_HESSIAN: 2>, 'ILL_CONDITIONED': <OptimizerStatus.ILL_CONDITIONED: 3>, 'DIVERGED': <OptimizerStatus.DIVERGED: 4>, 'FAILED': <OptimizerStatus.FAILED: 5>, 'STOPPED': <OptimizerStatus.STOPPED: 6>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class OrientationBetweenFactor(Factor):
    def __init__(self, id: typing.SupportsInt, var_1: Variable, var_2: Variable, dcm_21_expected: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 3]"] = ..., angle_sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create an OrientationBetweenFactor for PoseVariable or RotationVariable
        """
    def dcm_21_expected(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 3]"]:
        ...
class PlaneFactor(Factor):
    @typing.overload
    def __init__(self, id: typing.SupportsInt, point_var: Variable, plane_var: PlaneVariable, sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a PlaneFactor
        """
    @typing.overload
    def __init__(self, id: typing.SupportsInt, point_var: Variable, plane_var: PlaneVariable, sigma: typing.SupportsFloat, do_distance_scaling: bool, dist_scaling_r0: typing.SupportsFloat, dist_scaling_p0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> None:
        """
        Create a PlaneFactor with distance scaling
        """
class PlanePriorFactor(Factor):
    def __init__(self, id: typing.SupportsInt, plane: PlaneVariable, normal_prior: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], distance_prior: typing.SupportsFloat, normal_sigma: typing.SupportsFloat = 1.0, distance_sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a PlanePriorFactor
        """
class PlaneVariable(Variable):
    def __init__(self, id: typing.SupportsInt, normal_vector: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], distance: typing.SupportsFloat) -> None:
        """
        Create a PlaneVariable with normal vector and distance
        """
    def distance_from_origin(self) -> float:
        ...
    def distance_from_point(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> float:
        ...
    def unit_vector(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
class Pose2DBetweenFactor(Factor):
    def __init__(self, id: typing.SupportsInt, pose_a: Pose2DVariable, pose_b: Pose2DVariable, measured_between_variable: Variable, position_sigma: typing.SupportsFloat, angle_sigma: typing.SupportsFloat, local_frame: bool = False) -> None:
        """
        Create a Pose2DBetweenFactor
        """
class Pose2DPriorFactor(Factor):
    def __init__(self, id: typing.SupportsInt, pose_var: Pose2DVariable, pose_prior: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], position_sigma: typing.SupportsFloat, angle_sigma: typing.SupportsFloat) -> None:
        """
        Create a Pose2DPriorFactor
        """
class Pose2DVariable(Variable):
    def __init__(self, id: typing.SupportsInt, pose_2d: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> None:
        """
        Create a Pose2DVariable with 2D pose [x, y, theta]
        """
    def dcm_2d(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[2, 2]"]:
        ...
    def pos_2d(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[2, 1]"]:
        ...
    def set_pos_2d(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[2, 1]"]) -> None:
        ...
    def set_theta(self, arg0: typing.SupportsFloat) -> None:
        ...
    def theta(self) -> float:
        ...
class PoseKinematicState:
    pose: PoseVariable
    vel: GenericVariable
    @staticmethod
    def create(graph: FactorGraph, time: typing.SupportsFloat, pos_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], dcm_CW_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 3]"], vel_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"] | None = None, accel: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"] | None = None, angular_velocity: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"] | None = None) -> PoseKinematicState:
        ...
    def __init__(self) -> None:
        ...
    def predict_dcm_CW(self, dt: typing.SupportsFloat) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 3]"]:
        ...
    def predict_pos(self, dt: typing.SupportsFloat) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
    def predict_vel(self, dt: typing.SupportsFloat) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
    @property
    def accel(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"] | None:
        ...
    @accel.setter
    def accel(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"] | None) -> None:
        ...
    @property
    def angular_velocity(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"] | None:
        ...
    @angular_velocity.setter
    def angular_velocity(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"] | None) -> None:
        ...
    @property
    def time(self) -> float:
        ...
    @time.setter
    def time(self, arg0: typing.SupportsFloat) -> None:
        ...
class PoseOrientationBetweenFactor(Factor):
    def __init__(self, id: typing.SupportsInt, pose1: PoseVariable, pose2: PoseVariable, calibration_rotation_12: RotationVariable, angle_sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a PoseOrientationBetweenFactor
        """
class PoseOrientationPriorFactor(Factor):
    def __init__(self, id: typing.SupportsInt, pose: PoseVariable, rotvec_prior: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 3]"], sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a PoseOrientationPriorFactor
        """
class PosePositionBetweenFactor(Factor):
    def __init__(self, id: typing.SupportsInt, pose_a: PoseVariable, pose_b: PoseVariable, measured_diff: Variable, sigma: typing.SupportsFloat = 1.0, local_frame: bool = False) -> None:
        """
        Create a PosePositionBetweenFactor
        """
class PosePositionPriorFactor(Factor):
    def __init__(self, id: typing.SupportsInt, pose: PoseVariable, pos_prior: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a PosePositionPriorFactor
        """
class PoseVariable(Variable):
    @typing.overload
    def __init__(self, id: typing.SupportsInt, pose_CW_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[6, 1]"]) -> None:
        """
        Create a PoseVariable with SE(3) pose
        """
    @typing.overload
    def __init__(self, id: typing.SupportsInt, pos_W: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], dcm_CW: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 3]"]) -> None:
        """
        Create a PoseVariable with position and rotation matrix
        """
    def dcm_CW(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 3]"]:
        ...
    def pos_W(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
    def rot_CW(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
class PositionKinematicState:
    pos: PositionVariable
    vel: GenericVariable
    @staticmethod
    def create(graph: FactorGraph, time: typing.SupportsFloat, pos_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], vel_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"] | None = None, accel: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"] | None = None) -> PositionKinematicState:
        ...
    def __init__(self) -> None:
        ...
    def predict_pos(self, dt: typing.SupportsFloat) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
    def predict_vel(self, dt: typing.SupportsFloat) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
    @property
    def accel(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"] | None:
        ...
    @accel.setter
    def accel(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"] | None) -> None:
        ...
    @property
    def time(self) -> float:
        ...
    @time.setter
    def time(self, arg0: typing.SupportsFloat) -> None:
        ...
class PositionVariable(Variable):
    def __init__(self, id: typing.SupportsInt, pos_W_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> None:
        """
        Create a PositionVariable with 3D position
        """
    def pos_W(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
        ...
class RangeBearingFactor2D(Factor):
    def __init__(self, id: typing.SupportsInt, pose_var: Pose2DVariable, landmark_var: Variable, range_obs: typing.SupportsFloat, bearing_angle_obs: typing.SupportsFloat, range_sigma: typing.SupportsFloat = 1.0, bearing_sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a RangeBearingFactor2D
        """
    def bearing_angle_obs(self) -> float:
        ...
    def range_obs(self) -> float:
        ...
class ResidualKernel:
    def cost(self, arg0: typing.SupportsFloat) -> float:
        ...
    def weight(self, arg0: typing.SupportsFloat) -> float:
        ...
class RotationPriorFactor(Factor):
    def __init__(self, id: typing.SupportsInt, rotation: RotationVariable, dcm_AB_prior: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 3]"], sigma: typing.SupportsFloat = 1.0) -> None:
        """
        Create a RotationPriorFactor
        """
class RotationVariable(Variable):
    def __init__(self, id: typing.SupportsInt, dcm_AB: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 3]"]) -> None:
        """
        Create a RotationVariable with DCM
        """
    def dcm_AB(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 3]"]:
        ...
    def rotation(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 3]"]:
        ...
class SchurTimings:
    def __init__(self) -> None:
        ...
    @property
    def assemble_s(self) -> float:
        ...
    @property
    def backsub_s(self) -> float:
        ...
    @property
    def eliminate_s(self) -> float:
        ...
    @property
    def prepare_s(self) -> float:
        ...
    @property
    def reduced_solve_s(self) -> float:
        ...
    @property
    def solve_calls(self) -> int:
        ...
    @property
    def valid(self) -> bool:
        ...
class OptimizerTimings:
    def __init__(self) -> None:
        ...
    @property
    def hessian_s(self) -> float:
        ...
    @property
    def jacobian_s(self) -> float:
        ...
    @property
    def residual_s(self) -> float:
        ...
    @property
    def schur(self) -> SchurTimings:
        ...
    @property
    def solve_s(self) -> float:
        ...
    @property
    def total_s(self) -> float:
        ...
    @property
    def update_vars_s(self) -> float:
        ...
class SparseOptimizer:
    current_stats: OptimizerStats
    initial_stats: OptimizerStats
    def __init__(self) -> None:
        ...
    @typing.overload
    def estimate_covariance(self, variable: Variable) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], bool]:
        """
        Estimate covariance matrix for a specific variable, returns (matrix, valid)
        """
    @typing.overload
    def estimate_covariance(self, var_a: Variable, var_b: Variable) -> tuple[typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"], bool]:
        """
        Estimate cross-covariance block Cov(var_a, var_b), returns (matrix, valid)
        """
    def optimize(self) -> None:
        ...
    def prepare_to_estimate_covariances(self) -> None:
        ...
    def print_all_covariances(self) -> None:
        ...
    def settings(self) -> OptimizerSettings:
        ...
    def setup(self, arg0: FactorGraph, arg1: OptimizerSettings) -> None:
        ...
    def timings(self) -> OptimizerTimings:
        ...
class ImuNoiseParams:
    gyro_noise_density: float
    accel_noise_density: float
    integration_sigma: float
    gravity_W: numpy.typing.NDArray[numpy.float64]
    def __init__(self) -> None:
        ...
class ImuPredictedState:
    pos_W: numpy.typing.NDArray[numpy.float64]
    dcm_BW: numpy.typing.NDArray[numpy.float64]
    vel_W: numpy.typing.NDArray[numpy.float64]
    def __init__(self) -> None:
        ...
class ImuPreintegrator:
    def __init__(self, params: ImuNoiseParams = ..., accel_bias_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"] = ..., gyro_bias_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"] = ...) -> None:
        ...
    def reset(self, accel_bias_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], gyro_bias_init: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> None:
        ...
    def integrate(self, accel_B_meas: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], gyro_B_meas: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], dt: typing.SupportsFloat) -> None:
        ...
    def corrected_delta_R(self, gyro_bias: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> numpy.typing.NDArray[numpy.float64]:
        ...
    def corrected_delta_v(self, accel_bias: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], gyro_bias: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> numpy.typing.NDArray[numpy.float64]:
        ...
    def corrected_delta_p(self, accel_bias: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], gyro_bias: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> numpy.typing.NDArray[numpy.float64]:
        ...
    def predict(self, pose_i: PoseVariable, vel_i_W: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], accel_bias: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"], gyro_bias: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> ImuPredictedState:
        ...
    def delta_R(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    def delta_v(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    def delta_p(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    def total_dt(self) -> float:
        ...
    def num_samples(self) -> int:
        ...
    def covariance(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
class ImuPreintegrationFactor(Factor):
    def __init__(self, id: typing.SupportsInt, pose_i: PoseVariable, vel_i: Variable, pose_j: PoseVariable, vel_j: Variable, bias_i: Variable, preintegrator: ImuPreintegrator) -> None:
        """
        Create an ImuPreintegrationFactor
        """
    def dt(self) -> float:
        ...
    def preintegrator(self) -> ImuPreintegrator:
        ...
class TrapezoidalIntegrationFactor(Factor):
    def __init__(self, id: typing.SupportsInt, var_1: Variable, var_2: Variable, vel_1: Variable, vel_2: Variable, dt: typing.SupportsFloat, sigma: typing.SupportsFloat = 1.0, initial_index: typing.SupportsInt = 0) -> None:
        """
        Create a TrapezoidalIntegrationFactor
        """
    def dt(self) -> float:
        ...
    def initial_index(self) -> int:
        ...
class Variable:
    """
    """
    def apply_increment(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"]) -> None:
        ...
    def difference_from(self, reference: Variable) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
    def clone(self) -> Variable:
        ...
    def id(self) -> int:
        ...
    def is_constant(self) -> bool:
        ...
    def name(self) -> str:
        ...
    def set_constant(self, arg0: bool) -> None:
        ...
    def set_value_from_vector(self, arg0: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, 1]"]) -> None:
        ...
    def size(self) -> int:
        ...
    def type(self) -> VariableType:
        ...
    def type_name(self) -> str:
        ...
    def value(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        ...
class VariableType:
    """
    Members:
    
      none
    
      pose
    
      position
    
      inverse_range_landmark
    
      extrinsic_rotation
    
      generic
    
      plane
    
      pose_2d
    """
    __members__: typing.ClassVar[dict[str, VariableType]]  # value = {'none': <VariableType.none: 0>, 'pose': <VariableType.pose: 1>, 'position': <VariableType.position: 2>, 'inverse_range_landmark': <VariableType.inverse_range_landmark: 3>, 'extrinsic_rotation': <VariableType.extrinsic_rotation: 4>, 'generic': <VariableType.generic: 5>, 'plane': <VariableType.plane: 6>, 'pose_2d': <VariableType.pose_2d: 7>}
    extrinsic_rotation: typing.ClassVar[VariableType]  # value = <VariableType.extrinsic_rotation: 4>
    generic: typing.ClassVar[VariableType]  # value = <VariableType.generic: 5>
    inverse_range_landmark: typing.ClassVar[VariableType]  # value = <VariableType.inverse_range_landmark: 3>
    none: typing.ClassVar[VariableType]  # value = <VariableType.none: 0>
    plane: typing.ClassVar[VariableType]  # value = <VariableType.plane: 6>
    pose: typing.ClassVar[VariableType]  # value = <VariableType.pose: 1>
    pose_2d: typing.ClassVar[VariableType]  # value = <VariableType.pose_2d: 7>
    similarity_transform: typing.ClassVar[VariableType]  # value = <VariableType.similarity_transform: 8>
    position: typing.ClassVar[VariableType]  # value = <VariableType.position: 2>
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
def ExpMapSO3(omega: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 1]"]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 3]"]:
    """
    Exponential map from so(3) to SO(3). Converts a rotation vector to a rotation matrix.
    """
def LogMapSO3(R: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[3, 3]"]) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[3, 1]"]:
    """
    Logarithm map from SO(3) to so(3). Converts a rotation matrix to a rotation vector.
    """
@typing.overload
def connect_kinematics(graph: FactorGraph, s1: PositionKinematicState, s2: PositionKinematicState, sigmas: KinematicSigmas) -> list[Factor]:
    """
    Wire kinematic transition factors between two PositionKinematicStates
    """
@typing.overload
def connect_kinematics(graph: FactorGraph, s1: PoseKinematicState, s2: PoseKinematicState, sigmas: KinematicSigmas) -> list[Factor]:
    """
    Wire kinematic transition factors between two PoseKinematicStates
    """
AUTO_ID: int = -1
