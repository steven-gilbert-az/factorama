#include "pose_2d_prior_factor.hpp"
#include "factorama/random_utils.hpp"
#include <cmath>

namespace factorama
{
    Pose2DPriorFactor::Pose2DPriorFactor(int id, std::shared_ptr<Pose2DVariable> pose_var, const Eigen::Vector3d& pose_prior,
                                         double position_sigma, double angle_sigma)
        : pose_var_(pose_var)
        , pose_prior_(pose_prior)
    {
        id_ = id;
        assert(pose_var != nullptr && "pose_var cannot be nullptr");
        set_sigmas(Eigen::Vector3d(position_sigma, position_sigma, angle_sigma));
    }

    void Pose2DPriorFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        result.resize(3);
        result.head<2>() = pose_var_->pos_2d() - pose_prior_.head<2>();
        result(2) = wrap_angle(pose_var_->theta() - pose_prior_(2));
    }

    void Pose2DPriorFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 1);

        if (pose_var_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != size_) {
                jacobians[0].resize(size_, size_);
            }
            jacobians[0].setIdentity();
        }
    }

} // namespace factorama
