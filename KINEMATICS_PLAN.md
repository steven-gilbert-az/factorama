# Kinematics Feature Plan

> **TEMPORARY DOCUMENT:** Delete `KINEMATICS_PLAN.md` before merging the `kinematics` branch into `main` once this feature is complete.

## Goals
- Provide a clean, object-oriented way to represent kinematic states and transitions for:
  1. **Position only** (`pos`)
  2. **Position + velocity** (`pos`, `vel`), with optional **known/measured acceleration** input $a$ (e.g., gravity, control input, or accelerometer reading) — without needing an `acc` graph variable in the common case.
  3. **Optional estimated acceleration** (still composable directly from the same building blocks if a problem genuinely needs `acc` as an optimized variable, e.g., constant-acceleration target tracking).
- Keep full compatibility with every existing factor and utility (`BearingObservationFactor`, `PosePositionPriorFactor`, `GenericPriorFactor`, `PlotFactorGraph`, `estimate_covariance`, etc.) without introducing a monolithic 6D/9D `Variable` subclass.
- Eliminate repetitive manual factor wiring and `dt` bookkeeping when building multi-timestep trajectories in C++ and Python.
- Stay lean and DRY: reuse a single integration factor class across both `pos ↔ vel` and (if ever needed) `vel ↔ acc`.

## Non-Goals (for this phase)
- Full IMU preintegration (GTSAM-style `CombinedImuFactor` with gyro/accel biases and SO(3) attitude integration).
- Angular velocity / angular acceleration on SO(3) (can be added later as an extension once linear kinematics settle).
- Coupled continuous-time process noise covariance $Q(\Delta t)$ whitening across $(p, v)$ (keep independent per-equation sigmas first; separate variables leave room to add a coupled transition factor later if needed).
- Adding timestamps onto base `Variable` or time-window pruning onto `FactorGraph`.

---

## Proposed Architecture

### 1. Keep `Variable` timeless; bundle variables + metadata in `KinematicState`
`KinematicState` is a lightweight composite helper (not a `Variable` subclass) holding handles to 1–2 standard factorama variables plus optional metadata (`time` and known/measured `accel`):

```cpp
struct KinematicState
{
    double time = 0.0;
    std::shared_ptr<Variable> pos;          // required (e.g., LandmarkVariable, PoseVariable, GenericVariable)
    std::shared_ptr<GenericVariable> vel;   // optional graph variable (nullptr for pos-only)
    std::optional<Eigen::VectorXd> accel;   // optional known/measured accel metadata (not a graph variable)

    bool has_vel() const { return vel != nullptr; }
    bool has_accel() const { return accel.has_value(); }
    int pos_dim() const;                    // e.g., 3 for Landmark/Pose, 2 for Pose2D, or vel->size()

    // Convenience: extrapolate forward by dt (automatically uses accel if present) for initial guesses
    Eigen::VectorXd predict_pos(double dt) const;
    Eigen::VectorXd predict_vel(double dt) const;
};
```

Why this works well:
- `state.pos` is an ordinary variable already owned by `FactorGraph`, so all existing observation/prior factors work unchanged.
- Known/measured `accel` lives cleanly alongside `time` as optional metadata—no extra graph variables bloating the Hessian, and no extra parameter juggling when calling `connect_kinematics` or `predict_*`.
- Per-component `set_constant(true)` and `estimate_covariance(state.vel.get(), valid)` work out of the box.
- Factory helpers (e.g., `KinematicState::create(graph, ...)` using `AUTO_ID` / `emplace_variable`) create and register active components in one call.

### 2. Core math: `TrapezoidalIntegrationFactor` + offset difference factor
1. **`TrapezoidalIntegrationFactor(id, x1, x2, xdot1, xdot2, dt, sigma, initial_index = 0)`**:
   $$r = \frac{1}{\sigma}\left((x_2 - x_1) - \frac{\Delta t}{2}(\dot{x}_1 + \dot{x}_2)\right)$$
   - Supports `initial_index` on `x1`/`x2` so it can constrain the linear position slice `[0..dim)` of a `PoseVariable` or `Pose2DVariable` as well as a `LandmarkVariable` or `GenericVariable`.
   - Under constant acceleration $a$ on $[t_1, t_2]$, $v_2 = v_1 + a\Delta t$, so $\frac{v_1 + v_2}{2}\Delta t = v_1\Delta t + \frac{1}{2}a\Delta t^2$ **exactly**—it doesn't even need $a$ explicitly in the position residual.
   - If a caller ever *does* want to optimize an `acc` variable, the exact same factor works on `(v1, v2, a1, a2, dt)` (or `LinearVelocityFactor` for a single shared constant velocity/acceleration).
2. **Velocity / smoothness difference factor**:
   - Enforces `(x2 - x1) - expected_delta = 0` with optional `expected_delta` (default zero) and `initial_index`:
     - Pos-only random walk: `p2 - p1 = 0`
     - Constant-velocity smoothness ($a = 0$): `v2 - v1 = 0`
     - Known/measured acceleration $a_{\text{meas}}$: `v2 - v1 - a_meas * dt = 0`
   - Avoids having to allocate a dummy constant `GenericVariable` per timestep just to use `GenericBetweenFactor`.

### 3. Wiring helper: `connect_kinematics(graph, s1, s2, sigmas)`
Computes `dt = s2.time - s1.time` (throwing on `dt <= 0` or mismatched state shapes), reads `s1.accel` / `s2.accel` if set, and adds the appropriate factors via `graph.emplace_factor<...>`:

| Case | Factors added between `s1` and `s2` |
|---|---|
| **Pos only** | Smoothness on `pos`: `p2 - p1 = 0` (`sigma_pos`) |
| **Pos + Vel (no `accel`)** | `TrapezoidalIntegrationFactor(p1, p2, v1, v2, dt, sigma_pos)` + `v2 - v1 = 0` (`sigma_vel`) |
| **Pos + Vel + optional `accel` on `s1` (and/or `s2`)** | `TrapezoidalIntegrationFactor(p1, p2, v1, v2, dt, sigma_pos)` + `v2 - v1 - a_avg * dt = 0` (`sigma_vel`, using `0.5 * (*s1.accel + *s2.accel)` when both are set, or `*s1.accel` when only `s1` has it) |
| **Optional estimated `acc` variable** | Callers can still attach `TrapezoidalIntegrationFactor(v1, v2, a1, a2, dt, sigma_vel)` or `LinearVelocityFactor(v1, v2, a_const, dt, sigma_vel)` directly |

*(Optionally a `KinematicTrajectory` container later if needed—YAGNI until proven otherwise.)*

---

## Open Design Questions to Confirm Before Coding

1. **Which position variable types should `KinematicState` support out of the box?**
   - `LandmarkVariable` / `GenericVariable` (2D or 3D point trajectories)
   - `PoseVariable` (6D pose, constraining linear position indices `0..2`)
   - `Pose2DVariable` (3D pose, constraining linear position indices `0..1`)
   - All of the above via `Variable` + `pos_dim`?
2. **Noise scaling with `dt`:**
   - Should `sigmas` passed to `connect_kinematics` be raw per-step standard deviations, or continuous-time rates scaled automatically by $\sqrt{\Delta t}$ (for irregular timestamps)?
3. **Constant-delta difference factor naming:**
   - E.g. `DeltaPriorFactor` / `SmoothnessFactor` / `ConstantBetweenFactor` (`(x2 - x1) - delta = 0` with `delta = 0` default and `initial_index` support) vs. reusing `GenericBetweenFactor`.
4. **Python bindings:**
   - Expose `TrapezoidalIntegrationFactor`, the difference/smoothness factor, `KinematicState`, `connect_kinematics`, and `LinearVelocityFactor`'s `initial_index`?
   - Any `PlotFactorGraph` additions (e.g., velocity vectors), or defer?

---

## Implementation Plan (once open questions are resolved)

1. **Core factors**
   - Add `TrapezoidalIntegrationFactor` (`.hpp` / `.cpp`) with `initial_index` support and analytical Jacobians.
   - Add the constant-delta difference/smoothness factor with `initial_index` support.
   - Register in `CMakeLists.txt` (and `FactorType` if needed).
2. **Kinematics bundle & helper**
   - Add `kinematic_state.hpp` (`.cpp` if non-trivial): `KinematicState`, `KinematicSigmas`, creation helpers, `predict_*`, and `connect_kinematics(...)`.
3. **Python bindings & stubs**
   - Bind new factor(s) (with `py::keep_alive`), `KinematicState`, `connect_kinematics`, and `LinearVelocityFactor`'s `initial_index` in `_factorama.cpp`, `_factorama.pyi`, `__init__.pyi`.
4. **Focused tests ("less is more")**
   - Analytical vs. numerical Jacobian check for `TrapezoidalIntegrationFactor` (including `initial_index` on a 6D `PoseVariable`) and the difference/smoothness factor.
   - End-to-end optimizer test recovering a synthetic noisy trajectory for pos-only, pos/vel, and pos/vel with known acceleration (with irregular `dt`).
   - One concise Python test covering the workflow.
5. **Cleanup**
   - Verify `-Wall -Wextra` build, full C++ test suite, and `test_stubs.py`.
   - **Delete `KINEMATICS_PLAN.md`** before merging `kinematics` into `main`.
