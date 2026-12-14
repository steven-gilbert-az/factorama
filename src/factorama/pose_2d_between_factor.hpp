#pragma once

#include "factorama/base_types.hpp"
#include "factorama/pose_2d_variable.hpp"
#include <Eigen/Dense>
#include <cassert>

namespace factorama
{
    /**
     * @brief Relative constraint between two 2D poses
     *
     * Constrains the relative pose between two Pose2DVariables to match a measured
     * relative transformation. The measured transformation can be optionally solveable.
     * Handles angle wrapping gracefully - angles near -π and π are treated as equivalent.
     *
     * The residual is computed as:
     *   position_error = (pos_b - pos_a) - measured_between[0:2]
     *   angle_error = wrap((theta_b - theta_a) - measured_between[2])
     *
     * @code
     * Eigen::Vector3d measured_between(1.0, 0.5, PI/6);  // dx, dy, dtheta
     * auto between_var = std::make_shared<GenericVariable>(var_id++, measured_between);
     * double position_sigma = 0.1;
     * double angle_sigma = 0.05;
     * auto between_factor = std::make_shared<Pose2DBetweenFactor>(
     *     factor_id++, pose_a, pose_b, between_var.get(), position_sigma, angle_sigma);
     * @endcode
     */
    class Pose2DBetweenFactor final : public Factor
    {
    public:
        Pose2DBetweenFactor(int id, std::shared_ptr<Pose2DVariable> pose_a, std::shared_ptr<Pose2DVariable> pose_b, std::shared_ptr<Variable> measured_between_variable,
                            double position_sigma, double angle_sigma, bool local_frame = false);

        int residual_size() const override { return size_; }

        std::vector<std::shared_ptr<Variable>> variables() override { return {pose_a_, pose_b_, measured_between_variable_}; }

        FactorType::FactorTypeEnum type() const override { return FactorType::pose_2d_between; }

        std::string name() const override
        {
            return "Pose2DBetweenFactor(" + pose_a_->name() + ", " + pose_b_->name() + ", " +
                   measured_between_variable_->name() + ")";
        }

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<Pose2DVariable> pose_a_;
        std::shared_ptr<Pose2DVariable> pose_b_;
        std::shared_ptr<Variable> measured_between_variable_;
        bool local_frame_;
        int size_ = 3;
    };

} // namespace factorama
