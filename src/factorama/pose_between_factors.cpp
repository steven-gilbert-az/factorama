#include "factorama/pose_between_factors.hpp"
#include "factorama/rotation_variable.hpp"

namespace factorama
{
    void PoseOrientationBetweenFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 3);

        Eigen::Matrix3d dcm_P1W = pose1_->dcm_CW();
        Eigen::Matrix3d dcm_P2W = pose2_->dcm_CW();
        Eigen::Matrix3d dcm_P1_P2 = calibration_rotation_12_->rotation();
        Eigen::Matrix3d error = dcm_P2W * dcm_P1W.transpose() * dcm_P1_P2;
        Eigen::Vector3d residual_vec = LogMapSO3(error);

        Eigen::Matrix3d Jl_inv = compute_inverse_left_jacobian_so3(residual_vec);
        Eigen::Matrix3d Jr_inv = Jl_inv.transpose();

        if (pose1_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != 6) {
                jacobians[0].resize(size_, 6);
            }
            jacobians[0].setZero();
            jacobians[0].block<3, 3>(0, 3) = -Jr_inv * dcm_P1_P2.transpose();
        }

        if (pose2_->is_constant()) {
            jacobians[1] = Eigen::MatrixXd();
        } else {
            if (jacobians[1].rows() != size_ || jacobians[1].cols() != 6) {
                jacobians[1].resize(size_, 6);
            }
            jacobians[1].setZero();
            jacobians[1].block<3, 3>(0, 3) = Jl_inv;
        }

        if (calibration_rotation_12_->is_constant()) {
            jacobians[2] = Eigen::MatrixXd();
        } else {
            if (jacobians[2].rows() != size_ || jacobians[2].cols() != 3) {
                jacobians[2].resize(size_, 3);
            }
            jacobians[2] = Jr_inv * dcm_P1_P2.transpose();
        }
    }

    PoseBetweenFactor::PoseBetweenFactor(int id, std::shared_ptr<PoseVariable> pose_a, std::shared_ptr<PoseVariable> pose_b,
                                         std::shared_ptr<PoseVariable> measured_between, double position_sigma,
                                         double angle_sigma, bool local_frame)
        : pose_a_(pose_a)
        , pose_b_(pose_b)
        , measured_between_(measured_between)
        , local_frame_(local_frame)
    {
        id_ = id;
        assert(pose_a != nullptr && "pose_a cannot be nullptr");
        assert(pose_b != nullptr && "pose_b cannot be nullptr");
        assert(measured_between != nullptr && "measured_between cannot be nullptr");
        Eigen::Matrix<double, 6, 1> sigmas;
        sigmas << position_sigma, position_sigma, position_sigma,
                  angle_sigma, angle_sigma, angle_sigma;
        set_sigmas(sigmas);
    }

    void PoseBetweenFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        const Eigen::Vector3d diff_W = pose_b_->pos_W() - pose_a_->pos_W();
        if (local_frame_) {
            result.head<3>() = pose_a_->dcm_CW() * diff_W - measured_between_->pos_W();
        } else {
            result.head<3>() = diff_W - measured_between_->pos_W();
        }

        const Eigen::Matrix3d dcm_AW = pose_a_->dcm_CW();
        const Eigen::Matrix3d dcm_BW = pose_b_->dcm_CW();
        const Eigen::Matrix3d dcm_AB = measured_between_->dcm_CW();
        result.tail<3>() = LogMapSO3(dcm_BW * dcm_AW.transpose() * dcm_AB);
    }

    void PoseBetweenFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 3);

        const Eigen::Vector3d diff_W = pose_b_->pos_W() - pose_a_->pos_W();
        const Eigen::Matrix3d dcm_AW = pose_a_->dcm_CW();
        const Eigen::Matrix3d dcm_BW = pose_b_->dcm_CW();
        const Eigen::Matrix3d dcm_AB = measured_between_->dcm_CW();
        const Eigen::Vector3d rot_err = LogMapSO3(dcm_BW * dcm_AW.transpose() * dcm_AB);

        const Eigen::Matrix3d Jl_inv = compute_inverse_left_jacobian_so3(rot_err);
        const Eigen::Matrix3d Jr_inv = Jl_inv.transpose();

        // Jacobian w.r.t. pose_a (6x6)
        if (pose_a_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != 6) {
                jacobians[0].resize(size_, 6);
            }
            jacobians[0].setZero();
            if (local_frame_) {
                jacobians[0].block<3, 3>(0, 0) = -dcm_AW;
                jacobians[0].block<3, 3>(0, 3) = -skew_symmetric(dcm_AW * diff_W);
            } else {
                jacobians[0].block<3, 3>(0, 0).diagonal().array() = -1.0;
            }
            jacobians[0].block<3, 3>(3, 3) = -Jr_inv * dcm_AB.transpose();
        }

        // Jacobian w.r.t. pose_b (6x6)
        if (pose_b_->is_constant()) {
            jacobians[1] = Eigen::MatrixXd();
        } else {
            if (jacobians[1].rows() != size_ || jacobians[1].cols() != 6) {
                jacobians[1].resize(size_, 6);
            }
            jacobians[1].setZero();
            if (local_frame_) {
                jacobians[1].block<3, 3>(0, 0) = dcm_AW;
            } else {
                jacobians[1].block<3, 3>(0, 0).setIdentity();
            }
            jacobians[1].block<3, 3>(3, 3) = Jl_inv;
        }

        // Jacobian w.r.t. measured_between (6x6)
        if (measured_between_->is_constant()) {
            jacobians[2] = Eigen::MatrixXd();
        } else {
            if (jacobians[2].rows() != size_ || jacobians[2].cols() != 6) {
                jacobians[2].resize(size_, 6);
            }
            jacobians[2].setZero();
            jacobians[2].block<3, 3>(0, 0).diagonal().array() = -1.0;
            jacobians[2].block<3, 3>(3, 3) = Jr_inv * dcm_AB.transpose();
        }
    }

} // namespace factorama
