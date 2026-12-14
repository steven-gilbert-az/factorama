#include "plane_prior_factor.hpp"
#include <cassert>

namespace factorama
{

    PlanePriorFactor::PlanePriorFactor(int id, std::shared_ptr<PlaneVariable> plane, const Eigen::Vector3d& normal_prior,
                                       double distance_prior, double normal_sigma, double distance_sigma)
        : plane_(plane)
        , normal_prior_(normal_prior.normalized())
        , distance_prior_(distance_prior)
    {
        id_ = id;
        assert(plane != nullptr && "plane cannot be nullptr");
        assert(normal_prior.squaredNorm() > 0.0 && "normal_prior must be nonzero");
        set_sigmas(Eigen::Vector4d(normal_sigma, normal_sigma, normal_sigma, distance_sigma));
    }

    void PlanePriorFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        Eigen::Vector3d n_current = plane_->unit_vector();
        double d_current = plane_->distance_from_origin();

        result.resize(4);
        result.head<3>() = n_current - normal_prior_;
        result(3) = d_current - distance_prior_;
    }

    void PlanePriorFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 1);

        if (plane_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != size_) {
                jacobians[0].resize(size_, size_);
            }
            jacobians[0].setZero();

            Eigen::Vector3d n_current = plane_->unit_vector();
            jacobians[0].block<3, 3>(0, 0) =
                Eigen::Matrix3d::Identity() - n_current * n_current.transpose();
            jacobians[0](3, 3) = 1.0;
        }
    }

    std::vector<std::shared_ptr<Variable>> PlanePriorFactor::variables()
    {
        return {plane_};
    }

    std::string PlanePriorFactor::name() const
    {
        return "PlanePriorFactor(" + plane_->name() + ")";
    }

} // namespace factorama
