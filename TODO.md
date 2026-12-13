# TODO

## Short-Term

- **Combined 6-DOF pose factors & `SimilarityTransform` variable**:
  - Add combined 6-DOF `PosePriorFactor` and `PoseBetweenFactor` for `PoseVariable` (avoiding separate position + orientation factors and enabling correlated position–orientation covariance).
  - Add a first-class 7-DOF `SimilarityTransform` variable (3D rotation + translation + uniform scale) so local-to-global alignment does not require juggling three separate variables (`RotationVariable` + 3D/1D `GenericVariable`s).
- **Faster covariance extraction & joint/cross-variable blocks**: Speed up `SparseOptimizer` covariance extraction (e.g., Takahashi selected inverse on the Cholesky factor or batch extraction) so per-frame / multi-variable covariance queries do not run thousands of individual sparse solves, and support querying cross-variable / joint covariance blocks.
- **Factor/Variable enum hygiene, `type_name()`, & `AGENTS.md` checklist**:
  - Audit and update `FactorType::FactorTypeEnum` / `VariableType::VariableTypeEnum` (and their `*_names` tables) so all recently added factors/variables (`CoordinateTransformFactor`, `TrapezoidalIntegrationFactor`, `LinearDifferenceFactor`, `OrientationBetweenFactor`, `LinearVelocityFactor`, etc.) are registered.
  - Add `virtual std::string type_name() const` on `Factor` and `Variable` to make indexing and telemetry/serialization clean for custom types alongside the enums.
  - Create/update `AGENTS.md` in `factorama` with a mandatory checklist whenever adding a new variable or factor (enums, name tables, tests, docs).
- **Graph adjacency queries & factor enable/disable**: Add `FactorGraph::get_factors_for_variable(int var_id)` and lightweight `Factor::set_enabled(bool)` (for temporary gauge priors or outlier gating without remove/re-add churn).
- **Sliding-window marginalization for online tracking filters**: `FactorGraph::force_remove_variable()` supports simple window truncation, which works when recent measurements fully observe the state, but drops earlier baseline observability in problems like online bearings-only target tracking (BOTT) and long SLAM runs. Add a matrix-weighted marginalization prior factor (fed from Schur-complement marginalization) to preserve dropped history at the window boundary.
- **Body-frame IMU specific force & bias factor (ownship)**: `PoseKinematicState::accel` assumes world-frame linear acceleration. Supporting raw body-frame accelerometer readings ($a_W = R_{CW}^T f_C + g_W$) with optional gyro/accel bias `GenericVariable`s will require a dedicated factor that couples `PoseVariable::dcm_CW()` into the velocity transition Jacobians.
- **Avoid recomputing residuals for kerneled factors in `Linearizer::compute_jacobian()`**: `Linearizer::compute_jacobian()` currently re-evaluates `factor->compute_residual()` to compute IRLS weights so it does not depend on `compute_residual()` call order. If profiling shows this matters on kernel-heavy graphs, cache per-factor weights from the residual pass (or add a joint residual+Jacobian pass).
- **Consolidate `GraphLayout` / `Linearizer` factor-variable walks (optional)**: `GraphLayout::build()` and `Linearizer::build()` both walk `factor->variables()` for slightly different purposes (`FactorPlacement` vs `FactorPlan`/`JacobianBlock`). Unify only if the two walks need to share more state later.
- **Revisit `PlaneVariable` 4-parameter over-parameterization / Hessian nullspace**: `PlaneVariable` exposes 4 optimization parameters (`unit_vector` + `distance_from_origin`) for 3 geometric DoF, and both `PlaneFactor` and `PlanePriorFactor` project normal derivatives onto the tangent plane of `n`. That puts `[n, 0]^T` in the exact nullspace of `J^T J`, so unpinned planes hit `SINGULAR_HESSIAN` in Gauss-Newton unless a dummy `GenericPriorFactor` is attached (see `solver_benchmark.cpp`) or LM damping is used. Moving `PlaneVariable` to a 3-DoF tangent-space increment (like `PoseVariable` on SO(3))—or a minimal 3-parameter manifold update—would eliminate the nullspace cleanly, at the cost of updating `PlaneVariable`, `PlaneFactor`, and `PlanePriorFactor` Jacobians.

## Long-Term

- **Incremental `FactorGraph` / `SparseOptimizer` lifecycle & constancy tracking**: Automatically invalidate `FactorGraph` structure revision when a variable's constancy (`set_constant`) changes, and let `SparseOptimizer::optimize()` auto-refresh on structure changes instead of requiring callers to manually call `finalize_structure()` + `optimizer.setup()` before every incremental solve.

## Documented Friction (No Committed Action Yet)

- **Raw pointer vs. `std::shared_ptr` ownership mismatch in factor creation**: `FactorGraph::emplace_variable()` returns `std::shared_ptr<T>`, while factor constructors take raw `Variable*` pointers (requiring `.get()` boilerplate at call sites and risking dangling pointers if a variable is removed out from under a factor).
- **Schur-complement BA solver option**: `SparseOptimizer` currently factorizes the full `(poses + landmarks)` normal matrix with `SimplicialLDLT`. For large landmark maps (1,000+ landmarks), eliminating block-diagonal landmark variables via Schur complement first would substantially speed up bundle adjustment.
