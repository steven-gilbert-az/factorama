#pragma once
#include <cassert>
#include "factorama/base_types.hpp"
#include "factorama/rotation_variable.hpp"
#include "factorama/random_utils.hpp"

namespace factorama
{
    /**
     * @brief Prior constraint for rotation variables using SO(3) manifold
     *
     * Applies manifold-aware prior constraints to RotationVariable instances.
     * Uses proper SO(3) manifold operations.
     *
     * @code
     * Eigen::Matrix3d prior_rotation = Eigen::Matrix3d::Identity();
     * auto rotation_prior = std::make_shared<RotationPriorFactor>(
     *     factor_id++, rotation_var, prior_rotation, sigma);
     * @endcode
     */
    class RotationPriorFactor final : public Factor
    {
    public:
        RotationPriorFactor(int id, std::shared_ptr<RotationVariable> rotation, const Eigen::Matrix3d& dcm_AB_prior, double sigma = 1.0)
            : rotation_(rotation)
            , dcm_AB_prior_(dcm_AB_prior)
            , size_(3)
        {
            id_ = id;
            assert(rotation != nullptr && "rotation variable cannot be nullptr");
            set_sigma(sigma);
        }

        int residual_size() const override { return size_; }

        std::vector<std::shared_ptr<Variable>> variables() override { return {rotation_}; }

        std::string name() const override
        {
            return "RotationPriorFactor" + std::to_string(id()) + "(" + rotation_->name() + ")";
        }

        FactorType::FactorTypeEnum type() const override { return FactorType::rotation_prior; }

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override
        {
            Eigen::Matrix3d dcm_AB_current = rotation_->dcm_AB();
            Eigen::Matrix3d dcm_error = dcm_AB_current * dcm_AB_prior_.transpose();
            result = LogMapSO3(dcm_error);
        }

        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override
        {
            ensure_jacobian_count(jacobians, 1);

            if (rotation_->is_constant()) {
                jacobians[0] = Eigen::MatrixXd();
            } else {
                if (jacobians[0].rows() != size_ || jacobians[0].cols() != 3) {
                    jacobians[0].resize(size_, 3);
                }
                Eigen::Matrix3d dcm_AB_current = rotation_->dcm_AB();
                Eigen::Matrix3d dcm_error = dcm_AB_current * dcm_AB_prior_.transpose();
                Eigen::Vector3d rotvec_error = LogMapSO3(dcm_error);
                jacobians[0].block<3, 3>(0, 0) = compute_inverse_left_jacobian_so3(rotvec_error);
            }
        }

    private:
        std::shared_ptr<RotationVariable> rotation_;
        Eigen::Matrix3d dcm_AB_prior_;
        int size_;
    };

} // namespace factorama
