#pragma once
#include "factorama/base_types.hpp"

namespace factorama
{

    /**
     * @brief Constant-delta linear difference constraint between two variables
     *
     * Constrains a linear slice of two variables to differ by a constant expected delta:
     *   r = (1 / sigma) * ((x2[initial_index..] - x1[initial_index..]) - expected_delta)
     *
     * Covers smoothness / random-walk constraints (expected_delta = 0) and known-input
     * transitions (e.g., v2 - v1 = a_meas * dt) without allocating a dummy constant variable.
     */
    class LinearDifferenceFactor final : public Factor
    {
    public:
        LinearDifferenceFactor(int id, Variable *var_1, Variable *var_2,
                               const Eigen::VectorXd& expected_delta,
                               double sigma = 1.0, int initial_index = 0);

        LinearDifferenceFactor(int id, Variable *var_1, Variable *var_2,
                               double sigma = 1.0, int initial_index = 0, int dim = -1);

        int residual_size() const override { return size_; }
        double weight() const { return weight_; }
        int initial_index() const { return initial_index_; }
        const Eigen::VectorXd& expected_delta() const { return expected_delta_; }
        FactorType::FactorTypeEnum type() const override { return FactorType::generic_between; }
        std::string name() const override;

        Eigen::VectorXd compute_residual() const override;
        void compute_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;
        std::vector<Variable *> variables() override;

    private:
        void validate(double sigma) const;

        Variable *var_1_;
        Variable *var_2_;
        Eigen::VectorXd expected_delta_;
        double weight_;
        int initial_index_;
        int size_;
    };

} // namespace factorama
