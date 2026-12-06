# TODO

- **Avoid recomputing residuals for kerneled factors in `Linearizer::compute_jacobian()`**: `Linearizer::compute_jacobian()` currently re-evaluates `factor->compute_residual()` to compute IRLS weights so it does not depend on `compute_residual()` call order. If profiling shows this matters on kernel-heavy graphs, cache per-factor weights from the residual pass (or add a joint residual+Jacobian pass).
- **Consolidate `GraphLayout` / `Linearizer` factor-variable walks (optional)**: `GraphLayout::build()` and `Linearizer::build()` both walk `factor->variables()` for slightly different purposes (`FactorPlacement` vs `FactorPlan`/`JacobianBlock`). Unify only if the two walks need to share more state later.
