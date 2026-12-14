#include "pose_prior_factors.hpp"
#include <cassert>

namespace factorama
{

    PosePositionPriorFactor::PosePositionPriorFactor(int id, std::shared_ptr<PoseVariable> pose, const Eigen::Vector3d& pos_prior,
                                                     double sigma)
        : pose_(pose)
        , pos_prior_(pos_prior)
    {
        id_ = id;
        assert(pose != nullptr && "pose cannot be nullptr");
        set_sigma(sigma);
    }

    void PosePositionPriorFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        result = pose_->pos_W() - pos_prior_;
    }

    void PosePositionPriorFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 1);

        if (pose_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != 6) {
                jacobians[0].resize(size_, 6);
            }
            jacobians[0].setZero();
            jacobians[0].block<3, 3>(0, 0).setIdentity();
        }
    }

    std::vector<std::shared_ptr<Variable>> PosePositionPriorFactor::variables()
    {
        return {pose_};
    }

    std::string PosePositionPriorFactor::name() const
    {
        return "PosePositionPriorFactor(" + pose_->name() + ")";
    }

    PoseOrientationPriorFactor::PoseOrientationPriorFactor(int id, std::shared_ptr<PoseVariable> pose,
                                                           const Eigen::Matrix3d& dcm_CW_prior, double sigma)
        : pose_(pose)
    {
        id_ = id;
        assert(pose != nullptr && "pose cannot be nullptr");
        set_sigma(sigma);
        rot_CW_prior_ = LogMapSO3(dcm_CW_prior);
    }

    void PoseOrientationPriorFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        Eigen::Matrix3d dcm_CW_current = pose_->dcm_CW();
        Eigen::Matrix3d dcm_CW_prior = ExpMapSO3(rot_CW_prior_);
        Eigen::Matrix3d dcm_error = dcm_CW_current * dcm_CW_prior.transpose();
        result = LogMapSO3(dcm_error);
    }

    void PoseOrientationPriorFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 1);

        if (pose_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != 6) {
                jacobians[0].resize(size_, 6);
            }
            jacobians[0].setZero();

            Eigen::Matrix3d dcm_CW_current = pose_->dcm_CW();
            Eigen::Matrix3d dcm_CW_prior = ExpMapSO3(rot_CW_prior_);
            Eigen::Matrix3d dcm_error = dcm_CW_current * dcm_CW_prior.transpose();
            Eigen::Vector3d rotvec_error = LogMapSO3(dcm_error);

            jacobians[0].block<3, 3>(0, 3) = compute_inverse_left_jacobian_so3(rotvec_error);
        }
    }

    std::vector<std::shared_ptr<Variable>> PoseOrientationPriorFactor::variables()
    {
        return {pose_};
    }

    std::string PoseOrientationPriorFactor::name() const
    {
        return "PoseOrientationPriorFactor(" + pose_->name() + ")";
    }

    PosePriorFactor::PosePriorFactor(int id, std::shared_ptr<PoseVariable> pose, const Eigen::Vector3d& pos_prior,
                                     const Eigen::Matrix3d& dcm_CW_prior, double position_sigma,
                                     double angle_sigma)
        : pose_(pose)
        , pos_prior_(pos_prior)
        , dcm_CW_prior_(dcm_CW_prior)
    {
        id_ = id;
        assert(pose != nullptr && "pose cannot be nullptr");
        Eigen::Matrix<double, 6, 1> sigmas;
        sigmas << position_sigma, position_sigma, position_sigma,
                  angle_sigma, angle_sigma, angle_sigma;
        set_sigmas(sigmas);
    }

    PosePriorFactor::PosePriorFactor(int id, std::shared_ptr<PoseVariable> pose, const Eigen::Matrix<double, 6, 1>& pose_CW_prior,
                                     double position_sigma, double angle_sigma)
        : PosePriorFactor(id, pose, pose_CW_prior.head<3>(), ExpMapSO3(pose_CW_prior.tail<3>()),
                          position_sigma, angle_sigma)
    {
    }

    void PosePriorFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        result.head<3>() = pose_->pos_W() - pos_prior_;
        const Eigen::Matrix3d dcm_error = pose_->dcm_CW() * dcm_CW_prior_.transpose();
        result.tail<3>() = LogMapSO3(dcm_error);
    }

    void PosePriorFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 1);

        if (pose_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != 6) {
                jacobians[0].resize(size_, 6);
            }
            jacobians[0].setZero();
            jacobians[0].block<3, 3>(0, 0).setIdentity();
            const Eigen::Vector3d rotvec_error = LogMapSO3(pose_->dcm_CW() * dcm_CW_prior_.transpose());
            jacobians[0].block<3, 3>(3, 3) = compute_inverse_left_jacobian_so3(rotvec_error);
        }
    }

    std::vector<std::shared_ptr<Variable>> PosePriorFactor::variables()
    {
        return {pose_};
    }

    std::string PosePriorFactor::name() const
    {
        return "PosePriorFactor(" + pose_->name() + ")";
    }

} // namespace factorama
