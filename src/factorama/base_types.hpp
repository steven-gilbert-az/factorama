#pragma once
#include <Eigen/Dense>
#include <cstddef>
#include <memory>
#include <utility>
#include <cmath>
#include <stdexcept>
#include <variant>
#include <vector>
#include <iostream>
#include "kernels.hpp"

namespace factorama
{
    namespace VariableType
    {
        enum VariableTypeEnum
        {
            none = 0,
            pose,
            position,
            inverse_range_landmark,
            extrinsic_rotation,
            generic,
            plane,
            pose_2d,
            similarity_transform,
            custom,
            other,
            num_variable_types
        };

        // Bulletproof pattern: constexpr function ensures compile-time safety
        static constexpr std::array<const char *, num_variable_types> get_variable_names()
        {
            std::array<const char *, num_variable_types> names{};
            names[none] = "none";
            names[pose] = "pose";
            names[position] = "position";
            names[inverse_range_landmark] = "inverse_range_landmark";
            names[extrinsic_rotation] = "extrinsic_rotation";
            names[generic] = "generic";
            names[plane] = "plane";
            names[pose_2d] = "pose_2d";
            names[similarity_transform] = "similarity_transform";
            names[custom] = "custom";
            names[other] = "other";
            return names;
        }

        static constexpr auto variable_names = get_variable_names();

        // Compile-time safety: ensure we didn't miss any enum values
        static_assert(variable_names.size() == num_variable_types,
                      "VariableType: variable_names array size must match num_variable_types");

        // Additional safety: ensure no strings are null
        static_assert(variable_names[none] != nullptr && variable_names[pose] != nullptr &&
                          variable_names[position] != nullptr && variable_names[inverse_range_landmark] != nullptr &&
                          variable_names[extrinsic_rotation] != nullptr && variable_names[generic] != nullptr &&
                          variable_names[plane] != nullptr && variable_names[pose_2d] != nullptr &&
                          variable_names[similarity_transform] != nullptr,
                      "VariableType: all variable names must be non-null");
    } // namespace VariableType

    namespace FactorType
    {
        enum FactorTypeEnum
        {
            none = 0,
            bearing_observation,
            inverse_range_bearing,
            generic_prior,
            generic_between,
            pose_position_prior,
            pose_orientation_prior,
            pose_position_between,
            pose_orientation_between,
            plane_factor,
            plane_prior,
            bearing_observation_2d,
            range_bearing_2d,
            pose_2d_prior,
            pose_2d_between,
            rotation_prior,
            bearing_projection_2d,
            coordinate_transform,
            linear_velocity,
            linear_difference,
            orientation_between,
            trapezoidal_integration,
            pose_prior,
            pose_between,
            marginalization_prior,
            imu_preintegration,
            custom,
            other,
            num_factor_types
        };

        // Bulletproof pattern: constexpr function ensures compile-time safety
        static constexpr std::array<const char *, num_factor_types> get_factor_names()
        {
            std::array<const char *, num_factor_types> names{};
            names[none] = "none";
            names[bearing_observation] = "bearing_observation";
            names[inverse_range_bearing] = "inverse_range_bearing";
            names[generic_prior] = "generic_prior";
            names[generic_between] = "generic_between";
            names[pose_position_prior] = "pose_position_prior";
            names[pose_orientation_prior] = "pose_orientation_prior";
            names[pose_position_between] = "pose_position_between";
            names[pose_orientation_between] = "pose_orientation_between";
            names[plane_factor] = "plane_factor";
            names[plane_prior] = "plane_prior";
            names[bearing_observation_2d] = "bearing_observation_2d";
            names[range_bearing_2d] = "range_bearing_2d";
            names[pose_2d_prior] = "pose_2d_prior";
            names[pose_2d_between] = "pose_2d_between";
            names[rotation_prior] = "rotation_prior";
            names[bearing_projection_2d] = "bearing_projection_2d";
            names[coordinate_transform] = "coordinate_transform";
            names[linear_velocity] = "linear_velocity";
            names[linear_difference] = "linear_difference";
            names[orientation_between] = "orientation_between";
            names[trapezoidal_integration] = "trapezoidal_integration";
            names[pose_prior] = "pose_prior";
            names[pose_between] = "pose_between";
            names[marginalization_prior] = "marginalization_prior";
            names[imu_preintegration] = "imu_preintegration";
            names[custom] = "custom";
            names[other] = "other";
            return names;
        }

        static constexpr auto factor_names = get_factor_names();

        // Compile-time safety: ensure we didn't miss any enum values
        static_assert(factor_names.size() == num_factor_types,
                      "FactorType: factor_names array size must match num_factor_types");

        // Additional safety: ensure no strings are null
        static_assert(factor_names[none] != nullptr && factor_names[bearing_observation] != nullptr &&
                          factor_names[inverse_range_bearing] != nullptr && factor_names[generic_prior] != nullptr &&
                          factor_names[generic_between] != nullptr && factor_names[pose_position_prior] != nullptr &&
                          factor_names[pose_orientation_prior] != nullptr &&
                          factor_names[pose_position_between] != nullptr &&
                          factor_names[pose_orientation_between] != nullptr && factor_names[plane_factor] != nullptr &&
                          factor_names[plane_prior] != nullptr && factor_names[bearing_observation_2d] != nullptr &&
                          factor_names[range_bearing_2d] != nullptr && factor_names[pose_2d_prior] != nullptr &&
                          factor_names[pose_2d_between] != nullptr && factor_names[rotation_prior] != nullptr &&
                          factor_names[bearing_projection_2d] != nullptr &&
                          factor_names[coordinate_transform] != nullptr &&
                          factor_names[linear_velocity] != nullptr &&
                          factor_names[linear_difference] != nullptr &&
                          factor_names[orientation_between] != nullptr &&
                          factor_names[trapezoidal_integration] != nullptr &&
                          factor_names[pose_prior] != nullptr &&
                          factor_names[pose_between] != nullptr &&
                          factor_names[marginalization_prior] != nullptr &&
                          factor_names[imu_preintegration] != nullptr,
                      "FactorType: all factor names must be non-null");
    } // namespace FactorType

    /// Pass a negative ID (canonically AUTO_ID) to have FactorGraph assign a unique ID on insertion.
    constexpr int AUTO_ID = -1;

    class FactorGraph;

    /// Base class for all optimization variables in the factor graph
    ///
    /// Variables represent the state being optimized (poses, landmarks, etc.)
    /// Each variable has a vector representation for efficient optimization.
    class Variable
    {
        friend class FactorGraph;

    public:
        virtual ~Variable() = default;

        /// Get the dimension of this variable
        /// @return Dimension (e.g. 3 for rotations, 6 for poses)
        virtual int size() const = 0;

        /// Get the variable's current value as a vector
        /// @return Current variable value
        virtual const Eigen::VectorXd& value() const = 0;

        /// Set the variable from a new value vector
        /// @param x New value (used by optimizer)
        virtual void set_value_from_vector(const Eigen::VectorXd& x) = 0;

        /// Apply an increment to the current value
        /// @param dx Increment to apply (used by optimization algorithms)
        virtual void apply_increment(const Eigen::VectorXd& dx) = 0;

        /**
         * @brief Compute the local tangent-space increment `dx` that moves `reference` to `*this`.
         *
         * This is the inverse of `apply_increment(dx)`: calling `reference.apply_increment(dx)`
         * reproduces `*this`.
         * - For ordinary Euclidean variables (positions, velocities, generic vectors), this is
         *   simply `this->value() - reference.value()`.
         * - For rotation/pose/similarity variables, rotational components return the 3D axis-angle
         *   rotation vector (`LogMapSO3`) or wrapped 2D angle rather than subtracting raw vector elements.
         *
         * (In Lie-group / GTSAM terminology, this is the manifold box-minus operator: `*this ⊟ reference`.)
         *
         * @param reference Baseline state of the same variable type and dimension
         * @return Tangent-space increment `dx` of length `size()`
         */
        virtual Eigen::VectorXd difference_from(const Variable& reference) const
        {
            if (reference.size() != size()) {
                throw std::runtime_error("Variable::difference_from(): size mismatch");
            }
            return value() - reference.value();
        }

        /// Get the variable type enumeration
        /// @return Type identifier for this variable class
        virtual VariableType::VariableTypeEnum type() const = 0;
        virtual std::string type_name() const { return VariableType::variable_names[int(type())]; }

        /// Create a deep copy of this variable
        /// @return Shared pointer to cloned variable (used for numerical Jacobians)
        virtual std::shared_ptr<Variable> clone() const = 0;

        /// Get the unique identifier for this variable
        /// @return Variable ID used for indexing and identification
        virtual int id() const { return id_; }

        /// Get a human-readable name for this variable
        /// @return String description of this variable
        virtual std::string name() const { return VariableType::variable_names[int(type())] + std::to_string(id()); }

        /// Print variable information to the given stream
        virtual void print(std::ostream& os = std::cout) const
        {
            os << name() << '\n';
            os << "Value: " << value().transpose() << '\n';
        }

        /// Check if this variable is held constant during optimization
        /// @return True if variable should not be optimized
        virtual bool is_constant() const { return is_constant_; }

        virtual void set_constant(bool val) { is_constant_ = val; }

    protected:
        int id_;
        bool is_constant_ = false;
    };

    /**
     * @brief Base class for all constraints and measurements in the factor graph
     *
     * Factors represent relationships between variables (measurements, priors, relative constraints).
     * Each factor contributes a residual vector and jacobians to the optimization problem.
     */
    class Factor
    {
        friend class FactorGraph;

    public:
        /// Noise weighting representation applied to raw residuals and Jacobians:
        /// - double: scalar weight (1 / sigma), zero allocation fast path
        /// - Eigen::VectorXd: per-component diagonal weights (1 / sigma_i)
        /// - Eigen::MatrixXd: square-root information matrix L such that L^T L = Lambda = Sigma^-1
        using NoiseWeight = std::variant<double, Eigen::VectorXd, Eigen::MatrixXd>;

        virtual ~Factor() = default;

        void set_kernel(std::shared_ptr<ResidualKernel> kernel) { kernel_ = std::move(kernel); }
        const std::shared_ptr<ResidualKernel> &kernel() const { return kernel_; }

        /// Enable or disable this factor's contribution to residuals, Jacobians, and cost without removing it.
        void set_enabled(bool enabled) { enabled_ = enabled; }
        bool is_enabled() const { return enabled_; }

        /// Set isotropic scalar standard deviation (overrides any previous noise model).
        void set_sigma(double sigma);

        /// Set per-component standard deviations (overrides any previous noise model).
        void set_sigmas(const Eigen::VectorXd& sigmas);

        /// Set full-rank symmetric positive-definite covariance matrix Sigma (overrides any previous noise model).
        /// Internally caches square-root information L such that L^T L = Sigma^-1.
        void set_covariance(const Eigen::MatrixXd& covariance);

        /// Set symmetric positive (semi-)definite information matrix Lambda = Sigma^-1 (overrides any previous noise model).
        /// Internally caches square-root information L such that L^T L = Lambda.
        void set_information(const Eigen::MatrixXd& information);

        /// Set square-root information matrix L directly where L^T L = Lambda (overrides any previous noise model).
        void set_sqrt_information(const Eigen::MatrixXd& sqrt_info);

        const NoiseWeight& noise_weight() const { return noise_weight_; }
        bool has_matrix_weight() const { return std::holds_alternative<Eigen::MatrixXd>(noise_weight_); }

        /// IRLS weight rho'(s) for this factor's residual block.
        double weight(double squared_norm) const { return kernel_ ? kernel_->weight(squared_norm) : 1.0; }

        /// Robust cost contribution 0.5*rho(s); the quadratic cost when no kernel is set.
        double cost(double squared_norm) const
        {
            return 0.5 * (kernel_ ? kernel_->cost(squared_norm) : squared_norm);
        }

        /**
         * @brief Get the dimension of this factor's residual vector
         * @return Number of residual elements this factor contributes
         */
        virtual int residual_size() const = 0;

        /**
         * @brief Compute the whitened residual vector for current variable values
         * @return Whitened residual vector
         */
        Eigen::VectorXd compute_residual() const
        {
            Eigen::VectorXd result(residual_size());
            compute_residual(result);
            return result;
        }

        void compute_residual(Eigen::Ref<Eigen::VectorXd> result) const
        {
            compute_raw_residual(result);
            apply_noise_weight(result);
        }

        /**
         * @brief Compute whitened jacobians with respect to connected variables
         * @param jacobians Output vector of jacobian matrices (one per variable).
         *                  Empty (0x0) matrices indicate constant variables by convention.
         */
        void compute_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
        {
            compute_raw_jacobians(jacobians);
            apply_noise_weight(jacobians);
        }

        /**
         * @brief Get pointers to all variables this factor depends on
         * @return Vector of variable pointers in jacobian order
         */
        virtual std::vector<std::shared_ptr<Variable>> variables() = 0;

        virtual int id() const { return id_; };

        virtual std::string name() const { return FactorType::factor_names[int(type())] + std::to_string(id()); }
        virtual FactorType::FactorTypeEnum type() const = 0;
        virtual std::string type_name() const { return FactorType::factor_names[int(type())]; }

    protected:
        /// Subclasses implement unweighted (physical-unit) residual calculation.
        virtual void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const = 0;

        /// Subclasses implement unweighted (physical-unit) Jacobian calculation.
        virtual void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const = 0;

        int id_;

        std::shared_ptr<ResidualKernel> kernel_; // Nullptr - no kernel
        NoiseWeight noise_weight_ = 1.0;
        bool enabled_ = true;

    private:
        void apply_noise_weight(Eigen::Ref<Eigen::VectorXd> result) const
        {
            if (const auto *w = std::get_if<double>(&noise_weight_)) {
                if (*w != 1.0) {
                    result *= *w;
                }
            } else if (const auto *diag = std::get_if<Eigen::VectorXd>(&noise_weight_)) {
                result.array() *= diag->array();
            } else {
                const auto& L = std::get<Eigen::MatrixXd>(noise_weight_);
                result = (L * result).eval();
            }
        }

        void apply_noise_weight(std::vector<Eigen::MatrixXd>& jacobians) const
        {
            if (const auto *w = std::get_if<double>(&noise_weight_)) {
                if (*w != 1.0) {
                    for (auto& J : jacobians) {
                        if (J.size() != 0) {
                            J *= *w;
                        }
                    }
                }
            } else if (const auto *diag = std::get_if<Eigen::VectorXd>(&noise_weight_)) {
                for (auto& J : jacobians) {
                    if (J.size() != 0) {
                        J.array().colwise() *= diag->array();
                    }
                }
            } else {
                const auto& L = std::get<Eigen::MatrixXd>(noise_weight_);
                for (auto& J : jacobians) {
                    if (J.size() != 0) {
                        J = (L * J).eval();
                    }
                }
            }
        }
    };

    /// Make sure the Jacobian scratch vector has one entry per variable.
    /// Existing matrices are kept so repeated calls reuse their storage.
    inline void ensure_jacobian_count(std::vector<Eigen::MatrixXd>& jacobians, std::size_t count)
    {
        if (jacobians.size() != count) {
            jacobians.resize(count);
        }
    }
} // namespace factorama