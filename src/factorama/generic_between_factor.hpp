#pragma once
#include "factorama/base_types.hpp"
#include <cassert>

namespace factorama
{

    /**
     * @brief Generic linear relative constraint between variables
     *
     * Constrains the linear difference between two variables to match a measured difference variable.
     * Use only with linear variables (PositionVariable, GenericVariable) - not for
     * rotations or poses which require manifold-aware constraints.
     *
     * @code
     * auto relative_constraint = std::make_shared<GenericBetweenFactor>(
     *     factor_id++, var_a, var_b, measured_diff_variable, sigma);
     * @endcode
     */
    class GenericBetweenFactor final : public Factor
    {
    public:
        GenericBetweenFactor(int id, std::shared_ptr<Variable> var_a, std::shared_ptr<Variable> var_b, std::shared_ptr<Variable> measured_diff, double sigma = 1.0);

        int residual_size() const override { return size_; }
        FactorType::FactorTypeEnum type() const override { return FactorType::generic_between; }

        std::vector<std::shared_ptr<Variable>> variables() override;
        std::string name() const override;

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<Variable> var_a_;
        std::shared_ptr<Variable> var_b_;
        std::shared_ptr<Variable> measured_diff_;
        int size_;
    };

} // namespace factorama
