#pragma once
#include "factorama/base_types.hpp"
#include <Eigen/Dense>

namespace factorama
{

    /**
     * @brief Constant-delta SO(3) relative orientation constraint between two variables
     *
     * Supports both PoseVariable (rotation columns [3..5], dcm_CW) and RotationVariable
     * (rotation columns [0..2], dcm_AB), which share the same left-perturbation convention:
     *   R_new = ExpMapSO3(delta) * R
     *
     * Constrains R_2 * R_1^T to match a constant expected relative rotation dcm_21_expected:
     *   r = (1 / angle_sigma) * LogMapSO3(dcm_21_expected^T * R_2 * R_1^T)
     *
     * For world-to-body poses (dcm_CW) with body-frame angular velocity omega_C over dt,
     * dcm_21_expected = ExpMapSO3(-omega_C * dt). Default Identity enforces orientation smoothness.
     */
    class OrientationBetweenFactor final : public Factor
    {
    public:
        OrientationBetweenFactor(int id, Variable *var_1, Variable *var_2,
                                 const Eigen::Matrix3d& dcm_21_expected = Eigen::Matrix3d::Identity(),
                                 double angle_sigma = 1.0);

        int residual_size() const override { return 3; }
        double weight() const { return weight_; }
        Eigen::Matrix3d dcm_21_expected() const { return dcm_21_expected_T_.transpose(); }
        FactorType::FactorTypeEnum type() const override { return FactorType::generic_between; }
        std::string name() const override;

        Eigen::VectorXd compute_residual() const override;
        void compute_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;
        std::vector<Variable *> variables() override;

    private:
        Variable *var_1_;
        Variable *var_2_;
        int rot_col_1_;
        int rot_col_2_;
        Eigen::Matrix3d dcm_21_expected_T_;
        double weight_;
    };

} // namespace factorama
