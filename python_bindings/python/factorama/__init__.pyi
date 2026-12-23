"""

Factorama Python bindings

A Python interface to the Factorama C++ factor graph optimization library.
"""
from __future__ import annotations
from factorama._factorama import AUTO_ID
from factorama._factorama import BearingObservationFactor
from factorama._factorama import BearingObservationFactor2D
from factorama._factorama import BearingProjectionFactor2D
from factorama._factorama import CoordinateTransformFactor
from factorama._factorama import ImuNoiseParams
from factorama._factorama import ImuPredictedState
from factorama._factorama import ImuPreintegrationFactor
from factorama._factorama import ImuPreintegrator
from factorama._factorama import MarginalizationPriorFactor
from factorama._factorama import SimilarityTransformVariable
from factorama._factorama import PosePriorFactor
from factorama._factorama import PoseBetweenFactor
from factorama._factorama import CoordinateTransformType
from factorama._factorama import Factor
from factorama._factorama import FactorGraph
from factorama._factorama import FactorType
from factorama._factorama import GenericBetweenFactor
from factorama._factorama import GenericPriorFactor
from factorama._factorama import GenericVariable
from factorama._factorama import HuberKernel
from factorama._factorama import InverseRangeBearingFactor
from factorama._factorama import InverseRangeVariable
from factorama._factorama import PositionVariable
from factorama._factorama import LinearSolverType
from factorama._factorama import LinearVelocityFactor
from factorama._factorama import PlaneFactor
from factorama._factorama import PlanePriorFactor
from factorama._factorama import PlaneVariable
from factorama._factorama import Pose2DBetweenFactor
from factorama._factorama import Pose2DPriorFactor
from factorama._factorama import Pose2DVariable
from factorama._factorama import RangeBearingFactor2D
from factorama._factorama import ResidualKernel
from factorama._factorama import OptimizerMethod
from factorama._factorama import OptimizerSettings
from factorama._factorama import OptimizerStats
from factorama._factorama import OptimizerStatus
from factorama._factorama import OptimizerTimings
from factorama._factorama import SchurTimings
from factorama._factorama import PoseOrientationBetweenFactor
from factorama._factorama import PoseOrientationPriorFactor
from factorama._factorama import PosePositionBetweenFactor
from factorama._factorama import PosePositionPriorFactor
from factorama._factorama import PoseVariable
from factorama._factorama import RotationPriorFactor
from factorama._factorama import RotationVariable
from factorama._factorama import SparseOptimizer
from factorama._factorama import Variable
from factorama._factorama import VariableType
from factorama._factorama import ExpMapSO3
from factorama._factorama import LogMapSO3
from factorama._factorama import KinematicSigmas
from factorama._factorama import LinearDifferenceFactor
from factorama._factorama import OrientationBetweenFactor
from factorama._factorama import PoseKinematicState
from factorama._factorama import PositionKinematicState
from factorama._factorama import TrapezoidalIntegrationFactor
from factorama._factorama import connect_kinematics
from . import _factorama
from typing import Optional, Any

def PlotFactorGraph(
    factor_graph: FactorGraph,
    axis_handle: Optional[Any] = None,
    plot_covariance: bool = False,
    optimizer: Optional[SparseOptimizer] = None,
    plot_3d: bool = True
) -> Any: ...

__all__: list[str] = ['AUTO_ID', 'BearingObservationFactor', 'BearingObservationFactor2D', 'BearingProjectionFactor2D', 'CoordinateTransformFactor', 'ImuNoiseParams', 'ImuPredictedState', 'ImuPreintegrationFactor', 'ImuPreintegrator', 'MarginalizationPriorFactor', 'SimilarityTransformVariable', 'PosePriorFactor', 'PoseBetweenFactor', 'CoordinateTransformType', 'ExpMapSO3', 'Factor', 'FactorGraph', 'FactorType', 'GenericBetweenFactor', 'GenericPriorFactor', 'GenericVariable', 'HuberKernel', 'InverseRangeBearingFactor', 'InverseRangeVariable', 'KinematicSigmas', 'LinearDifferenceFactor', 'LinearSolverType', 'LinearVelocityFactor', 'LogMapSO3', 'OptimizerMethod', 'OptimizerSettings', 'OptimizerStats', 'OptimizerStatus', 'OptimizerTimings', 'OrientationBetweenFactor', 'PlaneFactor', 'PlanePriorFactor', 'PlaneVariable', 'PlotFactorGraph', 'Pose2DBetweenFactor', 'Pose2DPriorFactor', 'Pose2DVariable', 'PoseKinematicState', 'PoseOrientationBetweenFactor', 'PoseOrientationPriorFactor', 'PosePositionBetweenFactor', 'PosePositionPriorFactor', 'PoseVariable', 'PositionKinematicState', 'PositionVariable', 'RangeBearingFactor2D', 'ResidualKernel', 'RotationPriorFactor', 'RotationVariable', 'SchurTimings', 'SparseOptimizer', 'TrapezoidalIntegrationFactor', 'Variable', 'VariableType', 'connect_kinematics']
__version__: str
