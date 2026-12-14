#pragma once
#include "factorama/base_types.hpp"

namespace factorama
{

    /**
     * @brief Trapezoidal integration constraint between two states and their derivatives
     *
     * Constrains the change between two state variables to match the trapezoidal integral
     * of their derivatives over dt:
     *   r = (1 / sigma) * ((x2[initial_index..] - x1[initial_index..]) - 0.5 * dt * (xdot1 + xdot2))
     *
     * Exact under constant second derivative (e.g., constant acceleration on [t1, t2]).
     * Works with any linear slice of a Variable (PositionVariable, GenericVariable,
     * PoseVariable [0..2], Pose2DVariable [0..1]).
     */
    class TrapezoidalIntegrationFactor final : public Factor
    {
    public:
        TrapezoidalIntegrationFactor(int id, std::shared_ptr<Variable> var_1, std::shared_ptr<Variable> var_2,
                                     std::shared_ptr<Variable> vel_1, std::shared_ptr<Variable> vel_2,
                                     double dt, double sigma = 1.0, int initial_index = 0);

        int residual_size() const override { return size_; }
        double dt() const { return dt_; }
        int initial_index() const { return initial_index_; }
        FactorType::FactorTypeEnum type() const override { return FactorType::trapezoidal_integration; }
        std::string name() const override;

        std::vector<std::shared_ptr<Variable>> variables() override;

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<Variable> var_1_;
        std::shared_ptr<Variable> var_2_;
        std::shared_ptr<Variable> vel_1_;
        std::shared_ptr<Variable> vel_2_;
        double dt_;
        int initial_index_;
        int size_;
    };

} // namespace factorama
