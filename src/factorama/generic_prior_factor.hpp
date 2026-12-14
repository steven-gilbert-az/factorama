#pragma once
#include "factorama/base_types.hpp"
#include <cassert>

namespace factorama
{

    /**
     * @brief Generic linear prior constraint for linear variable types
     *
     * Applies linear prior constraints by penalizing deviations from expected values.
     * Use only with linear variables (PositionVariable, GenericVariable) - not for
     * rotations or poses which require manifold-aware constraints.
     *
     * @code
     * auto landmark_prior = std::make_shared<GenericPriorFactor>(
     *     factor_id++, landmark, Eigen::Vector3d(0.0, 0.0, 5.0), 1.0);
     * @endcode
     */
    class GenericPriorFactor final : public Factor
    {
    public:
        GenericPriorFactor(int id, std::shared_ptr<Variable> variable, const Eigen::VectorXd& prior_value, double sigma = 1.0)
            : variable_(variable)
            , prior_(prior_value)
            , size_(static_cast<int>(prior_value.size()))
        {
            id_ = id;
            assert(variable != nullptr && "variable cannot be nullptr");
            assert(prior_.size() == variable_->size() && "Prior size must match variable size");
            set_sigma(sigma);
        }

        int residual_size() const override { return size_; }

        std::vector<std::shared_ptr<Variable>> variables() override { return {variable_}; }

        std::string name() const override { return "GenericPriorFactor(" + variable_->name() + ")"; }

        FactorType::FactorTypeEnum type() const override { return FactorType::generic_prior; }

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override
        {
            result = variable_->value() - prior_;
        }

        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override
        {
            ensure_jacobian_count(jacobians, 1);

            if (variable_->is_constant()) {
                jacobians[0] = Eigen::MatrixXd();
            } else {
                if (jacobians[0].rows() != size_ || jacobians[0].cols() != size_) {
                    jacobians[0].resize(size_, size_);
                }
                jacobians[0].setIdentity();
            }
        }

    private:
        std::shared_ptr<Variable> variable_;
        Eigen::VectorXd prior_;
        int size_;
    };

} // namespace factorama
