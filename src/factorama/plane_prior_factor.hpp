#pragma once
#include <cassert>
#include "factorama/base_types.hpp"
#include "factorama/plane_variable.hpp"

namespace factorama
{

    /**
     * @brief Prior constraint on plane parameters
     *
     * Applies a prior constraint to both the normal vector and distance of a PlaneVariable.
     * Uses separate sigmas for orientation and distance since they have different units.
     *
     * @code
     * Eigen::Vector3d prior_normal(0.0, 0.0, 1.0);
     * double prior_distance = -5.0;
     * auto plane_prior = std::make_shared<PlanePriorFactor>(
     *     factor_id++, plane_var, prior_normal, prior_distance, 0.1, 0.5);
     * @endcode
     */
    class PlanePriorFactor final : public Factor
    {
    public:
        PlanePriorFactor(int id, std::shared_ptr<PlaneVariable> plane, const Eigen::Vector3d& normal_prior, double distance_prior,
                         double normal_sigma = 1.0, double distance_sigma = 1.0);

        int residual_size() const override { return size_; }
        FactorType::FactorTypeEnum type() const override { return FactorType::plane_prior; }

        std::vector<std::shared_ptr<Variable>> variables() override;
        std::string name() const override;

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<PlaneVariable> plane_;
        Eigen::Vector3d normal_prior_;
        double distance_prior_;
        int size_ = 4;
    };

} // namespace factorama
