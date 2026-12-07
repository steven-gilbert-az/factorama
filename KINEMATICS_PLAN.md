# Kinematics Feature Plan

> **TEMPORARY DOCUMENT:** Delete `KINEMATICS_PLAN.md` before merging the `kinematics` branch into `main` once this feature is complete.

## Goals
- Provide a clean, object-oriented way to represent kinematic states at three fidelity levels:
  1. **Position only** (`pos`)
  2. **Position + velocity** (`pos`, `vel`)
  3. **Position + velocity + acceleration** (`pos`, `vel`, `acc`)
- Keep full compatibility with every existing factor and utility (`BearingObservationFactor`, `PosePositionPriorFactor`, `GenericPriorFactor`, `PlotFactorGraph`, `estimate_covariance`, etc.) without introducing a monolithic 6D/9D `Variable` subclass.
- Eliminate repetitive manual factor wiring and `dt` bookkeeping when building multi-timestep trajectories in C++ and Python.
- Stay lean and DRY: reuse a single integration factor class across both `pos ↔ vel` and `vel ↔ acc`.

## Non-Goals (for this phase)
- Full IMU preintegration (GTSAM-style `CombinedImuFactor` with gyro/accel biases and SO(3) attitude integration).
- Angular velocity / angular acceleration on SO(3) (can be added later as an extension once linear kinematics settle).
- Coupled continuous-time process noise covariance $Q(\Delta t)$ whitening across $(p, v, a)$ (keep independent per-equation sigmas first; separate variables leave room to add a coupled transition factor later if needed).
- Adding timestamps onto base `Variable` or time-window pruning onto `FactorGraph`.

---

## Proposed Architecture

### 1. Keep `Variable` timeless; bundle variables in `KinematicState`
`KinematicState` is a lightweight composite helper (not a `Variable` subclass) holding handles to 1–3 standard factorama variables plus a timestamp:

```cpp
struct KinematicState
{
    double time = 0.0;
    std::shared_ptr<Variable> pos;          // required (e.g., LandmarkVariable, PoseVariable, GenericVariable)
    std::shared_ptr<GenericVariable> vel;   // optional (nullptr for pos-only)
    std::shared_ptr<GenericVariable> acc;   // optional (nullptr for pos-only or pos/vel)

    bool has_vel() const { return vel != nullptr; }
    bool has_acc() const { return acc != nullptr; }
    int pos_dim() const;                    // e.g., 3 for Landmark/Pose, 2 for Pose2D, or vel->size()

    // Convenience: extrapolate position/velocity forward by dt for initial guesses
    Eigen::VectorXd predict_pos(double dt) const;
    Eigen::VectorXd predict_vel(double dt) const;
};
```

Why this works well:
- `state.pos` is an ordinary variable already owned by `FactorGraph`, so all existing observation/prior factors work unchanged.
- Per-component `set_constant(true)` and `estimate_covariance(state.vel.get(), valid)` work out of the box.
- Factory helpers (e.g., `KinematicState::create(graph, ...)` using `AUTO_ID` / `emplace_variable`) create and register all active components in one call.

### 2. Core math: one reusable `TrapezoidalIntegrationFactor`
A single linear factor connecting `(x1, x2, xdot1, xdot2)` over `dt`:

$$r = \frac{1}{\sigma}\left((x_2 - x_1) - \frac{\Delta t}{2}(\dot{x}_1 + \dot{x}_2)\right)$$

- Supports `initial_index` on `x1`/`x2` (default `0`, matching `LinearVelocityFactor`) so it can constrain the linear position slice `[0..dim)` of a `PoseVariable` or `Pose2DVariable` as well as a `LandmarkVariable` or `GenericVariable`.
- Under constant acceleration on $[t_1, t_2]$, $v_2 = v_1 + a\Delta t$, so $\frac{v_1 + v_2}{2}\Delta t = v_1\Delta t + \frac{1}{2}a\Delta t^2$ **exactly**.
- Therefore the **exact same factor class** handles both:
  - `pos ↔ vel`: `(p1, p2, v1, v2, dt, sigma_pos)`
  - `vel ↔ acc`: `(v1, v2, a1, a2, dt, sigma_vel)`
- Existing `LinearVelocityFactor` remains useful for the single shared constant-velocity case (`p2 - p1 - v_const * dt = 0`), since `Linearizer` requires distinct non-constant variables within a single factor.

### 3. Smoothness / random-walk factor on the highest derivative
Connecting two states also needs a continuity prior on the highest present derivative (`p2 - p1 = 0`, `v2 - v1 = 0`, or `a2 - a1 = 0`):
- Option A: Small `ZeroBetweenFactor` / `SmoothnessFactor(id, var_a, var_b, sigma, initial_index = 0)` — avoids allocating a dummy constant zero `GenericVariable` for every timestep just to feed `GenericBetweenFactor`.
- Option B: Reuse `GenericBetweenFactor` with a shared constant zero `GenericVariable` (clunkier for callers, doesn't support `initial_index` on `PoseVariable`).
- **Recommendation:** Option A (`SmoothnessFactor` or `DifferencePriorFactor`, ~40 lines total).

### 4. Wiring helper: `connect_kinematics(graph, s1, s2, sigmas)`
Computes `dt = s2.time - s1.time` (asserting/throwing on `dt <= 0` or mismatched state shapes) and adds the appropriate factors via `graph.emplace_factor<...>`:

| State level | Factors added between `s1` and `s2` |
|---|---|
| **Pos only** | Smoothness on `pos`: `p2 - p1 = 0` (`sigma_pos`) |
| **Pos + Vel** | `TrapezoidalIntegrationFactor(p1, p2, v1, v2, dt, sigma_pos)` + smoothness on `vel`: `v2 - v1 = 0` (`sigma_vel`) |
| **Pos + Vel + Acc** | `TrapezoidalIntegrationFactor(p1, p2, v1, v2, dt, sigma_pos)` + `TrapezoidalIntegrationFactor(v1, v2, a1, a2, dt, sigma_vel)` + smoothness on `acc`: `a2 - a1 = 0` (`sigma_acc`) |

*(And optionally a `KinematicTrajectory` container later if needed, though a plain `std::vector<KinematicState>` + `connect_kinematics` may be enough—YAGNI until proven otherwise.)*

---

## Open Design Questions to Confirm Before Coding

1. **Which position variable types should `KinematicState` support out of the box?**
   - `LandmarkVariable` / `GenericVariable` (2D or 3D point trajectories)
   - `PoseVariable` (6D pose, constraining linear position indices `0..2`)
   - `Pose2DVariable` (3D pose, constraining linear position indices `0..1`)
   - All of the above via `Variable*` + `pos_dim`?
2. **Noise scaling with `dt`:**
   - Should `sigmas` passed to `connect_kinematics` be raw per-step standard deviations, or continuous-time spectral-density rates scaled automatically by $\sqrt{\Delta t}$ (for random-walk smoothness on irregular timestamps)?
3. **Smoothness factor vs. `GenericBetweenFactor`:**
   - Confirm whether adding a small `SmoothnessFactor` (or `ZeroBetweenFactor`) is preferred over reusing `GenericBetweenFactor` with a dummy zero variable.
4. **Python bindings:**
   - Expose `TrapezoidalIntegrationFactor`, `SmoothnessFactor`, `KinematicState`, `connect_kinematics` (and bind `initial_index` on `LinearVelocityFactor` while we're there)?
   - Any `PlotFactorGraph` additions (e.g., velocity vectors), or defer?

---

## Implementation Plan (once open questions are resolved)

1. **Core factors**
   - Add `TrapezoidalIntegrationFactor` (`.hpp` / `.cpp`) with `initial_index` support and analytical Jacobians.
   - Add `SmoothnessFactor` (if chosen) with `initial_index` support.
   - Register in `CMakeLists.txt` (and `FactorType` if needed).
2. **Kinematics bundle & helper**
   - Add `kinematic_state.hpp` (`.cpp` if non-trivial): `KinematicState`, `KinematicSigmas`, creation helpers, `predict_*`, and `connect_kinematics(...)`.
3. **Python bindings & stubs**
   - Bind new factor(s) (with `py::keep_alive`), `KinematicState`, `connect_kinematics`, and `LinearVelocityFactor`'s `initial_index` in `_factorama.cpp`, `_factorama.pyi`, `__init__.pyi`.
4. **Focused tests ("less is more")**
   - Analytical vs. numerical Jacobian check for `TrapezoidalIntegrationFactor` (including `initial_index` on a 6D `PoseVariable`) and `SmoothnessFactor`.
   - End-to-end optimizer test recovering a synthetic noisy trajectory for pos-only, pos/vel, and pos/vel/acc (with irregular `dt`).
   - One concise Python test covering the workflow.
5. **Cleanup**
   - Verify `-Wall -Wextra` build, full C++ test suite, and `test_stubs.py`.
   - **Delete `KINEMATICS_PLAN.md`** before merging `kinematics` into `main`.
