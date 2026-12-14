#pragma once
#include "factorama/base_types.hpp"
#include <cassert>

namespace factorama
{

    /**
     * @brief linear velocity between variables
     * initialized with variable1, variable2, and a generic velocity variable
     * NOTE: The velocity variable could have a smaller dimensionality than var1 / var2
     * If so, it is assumed to only constrain the first N states.
     * E.g. var1 - pose, var2 - pose
     * velocity_var = 3d (position only) velocity
     * this works because the pose's first three states are position (linear)
     *
     * @code
     * auto vel_factor = std::make_shared<VelocityFactor>(
     *     factor_id++, var_1, var_2, velocity_variable, dt, sigma);
     * @endcode
     */
    class LinearVelocityFactor final : public Factor
    {
    public:
        LinearVelocityFactor(int id, std::shared_ptr<Variable> var_1, std::shared_ptr<Variable> var_2, std::shared_ptr<Variable> velocity_variable, double dt,
                             double sigma = 1.0, int initial_index = 0);

        int residual_size() const override { return size_; }
        FactorType::FactorTypeEnum type() const override { return FactorType::linear_velocity; }

        std::vector<std::shared_ptr<Variable>> variables() override;

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<Variable> var_1_;
        std::shared_ptr<Variable> var_2_;
        std::shared_ptr<Variable> velocity_variable_;
        double dt_;
        int initial_index_;
        int size_;
    };

} // namespace factorama
