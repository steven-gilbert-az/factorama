#include "pose_variable.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>

namespace factorama
{

    PoseVariable::PoseVariable(int id, const Eigen::Matrix<double, 6, 1>& pose_CW_init)
        : pose_CW_(pose_CW_init)
    {
        id_ = id;
        recompute_dcm_CW();
    }

    PoseVariable::PoseVariable(int id, const Eigen::Vector3d pos_W, const Eigen::Matrix3d dcm_CW)
    {
        id_ = id;
        pose_CW_ = Eigen::VectorXd(6);
        pose_CW_.segment<3>(0) = pos_W;

        Eigen::AngleAxisd aa(dcm_CW);
        pose_CW_.segment<3>(3) = aa.axis() * aa.angle();
        recompute_dcm_CW();
    }

    void PoseVariable::set_value_from_vector(const Eigen::VectorXd& x)
    {
        if (x.size() != size()) {
            throw std::runtime_error("set_value_from_vector(): size mismatch");
        }
        pose_CW_ = x;
        recompute_dcm_CW();
    }

    void PoseVariable::apply_increment(const Eigen::VectorXd& dx)
    {
        if (dx.size() != size()) {
            throw std::runtime_error("apply_increment(): size mismatch");
        }

        // Translation increment: linear add
        pose_CW_.segment<3>(0) += dx.segment<3>(0);

        // Rotation increment:
        // Current rotation as matrix
        Eigen::Matrix3d R = dcm_CW();

        // Increment rotation vector (tangent space)
        Eigen::Vector3d delta_rot = dx.segment<3>(3);

        // Apply incremental rotation on manifold: R_new = exp(delta_rot) * R
        Eigen::Matrix3d R_new = ExpMapSO3(delta_rot) * R; // left-multiply perturbation convention

        // Update rotation vector (log map)
        Eigen::Vector3d rot_vec_new = LogMapSO3(R_new);

        pose_CW_.segment<3>(3) = rot_vec_new;
        recompute_dcm_CW();
    }

    Eigen::VectorXd PoseVariable::difference_from(const Variable& reference) const
    {
        const auto *ref = dynamic_cast<const PoseVariable *>(&reference);
        if (ref == nullptr) {
            throw std::runtime_error("PoseVariable::difference_from(): reference must be a PoseVariable");
        }
        Eigen::VectorXd dx(6);
        dx.segment<3>(0) = pos_W() - ref->pos_W();
        dx.segment<3>(3) = LogMapSO3(dcm_CW_ * ref->dcm_CW_.transpose());
        return dx;
    }

    const Eigen::Matrix3d& PoseVariable::dcm_CW() const
    {
        return dcm_CW_;
    }

    void PoseVariable::recompute_dcm_CW()
    {
        dcm_CW_ = ExpMapSO3(rot_CW());
    }

    void PoseVariable::set_pose_vector(Eigen::Matrix<double, 6, 1> pose)
    {
        pose_CW_ = pose;
        recompute_dcm_CW();
    }

    void PoseVariable::set_pos_W(const Eigen::Vector3d& pos_W)
    {
        pose_CW_.segment<3>(0) = pos_W;
    }

    void PoseVariable::set_dcm_CW(const Eigen::Matrix3d& dcm_CW)
    {
        Eigen::AngleAxisd aa(dcm_CW);
        pose_CW_.segment<3>(3) = aa.axis() * aa.angle();
        recompute_dcm_CW(); // This may be ever so slightly different than the input dcm_CW;
    }

    void PoseVariable::print(std::ostream& os) const
    {
        os << name() << '\n';
        os << "pos:" << pos_W() << '\n';
        os << "dcm_CW: " << dcm_CW() << '\n';
    }

    std::shared_ptr<Variable> PoseVariable::clone() const
    {
        return std::make_shared<PoseVariable>(*this);
    }

} // namespace factorama