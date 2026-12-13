# factorama Agent Instructions

- **Ownership:** User-Owned. Follow `user-owned-project-rules.md` (surgical diffs, simplicity first, verify before claiming done).
- **GitHub Remote:** Only `push`/`pull` when explicitly directed by Steven; commit locally on a feature branch.

## Build & Test
- Configure & build: `cmake -B build && cmake --build build -j`
- C++ tests: `ctest --test-dir build --output-on-failure`
- Python tests (after building `_factorama`): `pytest python_bindings/test/`

## Mandatory Checklist When Adding a New Variable or Factor
Whenever you add a new built-in `Variable` or `Factor` subclass, complete **every** step in the same change:

1. **Enum & Name Table (`src/factorama/base_types.hpp`)**:
   - Add a dedicated entry to `VariableType::VariableTypeEnum` or `FactorType::FactorTypeEnum` (do not reuse `generic_between`, `bearing_observation`, or `custom` for built-in types).
   - Add the matching snake_case string in `get_variable_names()` / `get_factor_names()` and extend the `static_assert` non-null check.
2. **Noise Weighting (`Factor` subclasses)**:
   - Implement `protected: compute_raw_residual(...)` and `compute_raw_jacobians(...)` in physical units (do not add a per-factor `weight_` field).
   - Initialize the base noise model in the constructor via `set_sigma(...)` or `set_sigmas(...)`.
3. **Introspection**:
   - Return the new enum from `type()` (`type_name()` inherits the enum name automatically; custom user factors/variables outside the enum should override `type_name()`).
4. **Build System (`CMakeLists.txt`)**:
   - Add any new `.cpp` file to `target_sources(factorama PRIVATE ...)`.
5. **Python Bindings & Stubs (`python_bindings/python/factorama/`)**:
   - Add the new enum value to `_factorama.cpp` and `_factorama.pyi`.
   - Bind the new class in `_factorama.cpp` and update `_factorama.pyi` so `test_stubs.py` passes.
6. **Tests (`src/factorama_test/`)**:
   - Add residual sanity tests and analytical-vs-numerical Jacobian verification (`ComputeNumericalJacobians`).
