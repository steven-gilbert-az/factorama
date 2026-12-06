#include "plane_prior_factor.hpp"
#include <cassert>

namespace factorama
{

    PlanePriorFactor::PlanePriorFactor(int id, PlaneVariable *plane, const Eigen::Vector3d& normal_prior,
                                       double distance_prior, double normal_sigma, double distance_sigma)
        : plane_(plane)
        , normal_prior_(normal_prior.normalized())
        , distance_prior_(distance_prior)
        , weight_normal_(1.0 / normal_sigma)
        , weight_distance_(1.0 / distance_sigma)
    {
        id_ = id;
        assert(plane != nullptr && "plane cannot be nullptr");
        assert(normal_sigma > 0.0 && "normal_sigma must be greater than zero");
        assert(distance_sigma > 0.0 && "distance_sigma must be greater than zero");
        assert(normal_prior.squaredNorm() > 0.0 && "normal_prior must be nonzero");
    }

    Eigen::VectorXd PlanePriorFactor::compute_residual() const
    {
        Eigen::VectorXd result(residual_size());
        compute_residual(result);
        return result;
    }

    void PlanePriorFactor::compute_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        Eigen::Vector3d n_current = plane_->unit_vector();
        double d_current = plane_->distance_from_origin();

        result.resize(4);

        // Normal residual (first 3 components): chordal difference on S^2.
        // ||n - n_prior|| = 2*sin(theta/2) has a unique minimum at n == n_prior
        // (unlike tangent-projected sin(theta), which vanishes at -n_prior).
        result.head<3>() = weight_normal_ * (n_current - normal_prior_);

        // Distance residual (last component)
        result(3) = weight_distance_ * (d_current - distance_prior_);
    }

    void PlanePriorFactor::compute_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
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

            // apply_increment normalizes n, so dn = (I - n*n^T) * dx
            jacobians[0].block<3, 3>(0, 0) =
                weight_normal_ * (Eigen::Matrix3d::Identity() - n_current * n_current.transpose());

            // Distance residual w.r.t. distance
            jacobians[0](3, 3) = weight_distance_;
        }
    }

    std::vector<Variable *> PlanePriorFactor::variables()
    {
        return {plane_};
    }

    std::string PlanePriorFactor::name() const
    {
        return "PlanePriorFactor(" + plane_->name() + ")";
    }

} // namespace factorama
