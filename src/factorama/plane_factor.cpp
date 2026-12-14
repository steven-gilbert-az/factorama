#include "plane_factor.hpp"
#include <cassert>

namespace factorama
{

    PlaneFactor::PlaneFactor(int id, std::shared_ptr<Variable> point_var, std::shared_ptr<PlaneVariable> plane_var, double sigma)
        : PlaneFactor(id, point_var, plane_var, sigma, false, 1.0, Eigen::Vector3d::Zero())
    {
    }

    PlaneFactor::PlaneFactor(int id, std::shared_ptr<Variable> point_var, std::shared_ptr<PlaneVariable> plane_var, double sigma,
                             bool do_distance_scaling, double dist_scaling_r0, Eigen::Vector3d dist_scaling_p0)
        : point_var_(point_var)
        , plane_var_(plane_var)
        , do_distance_scaling_(do_distance_scaling)
        , dist_scaling_r0_(dist_scaling_r0)
        , dist_scaling_p0_(dist_scaling_p0)
    {
        id_ = id;
        assert(point_var != nullptr && "point_var cannot be nullptr");
        assert(plane_var != nullptr && "plane_var cannot be nullptr");
        assert(point_var_->size() == 3 && "PlaneFactor: point variable must be 3D");
        set_sigma(sigma);
    }

    void PlaneFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        result.resize(1);
        if (!do_distance_scaling_) {
            Eigen::Vector3d point_pos = point_var_->value();
            result(0) = plane_var_->distance_from_point(point_pos);
        } else {
            Eigen::Vector3d p = point_var_->value();
            Eigen::Vector3d diff = p - dist_scaling_p0_;
            double r = diff.norm();
            double scale = 1.0 + r / dist_scaling_r0_;
            result(0) = plane_var_->distance_from_point(p) / scale;
        }
    }

    void PlaneFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 2);

        if (!do_distance_scaling_) {
            Eigen::Vector3d point_pos = point_var_->value();
            Eigen::Vector3d normal = plane_var_->unit_vector();

            if (point_var_->is_constant()) {
                jacobians[0] = Eigen::MatrixXd();
            } else {
                if (jacobians[0].rows() != size_ || jacobians[0].cols() != 3) {
                    jacobians[0].resize(size_, 3);
                }
                jacobians[0] = normal.transpose();
            }

            if (plane_var_->is_constant()) {
                jacobians[1] = Eigen::MatrixXd();
            } else {
                if (jacobians[1].rows() != size_ || jacobians[1].cols() != 4) {
                    jacobians[1].resize(size_, 4);
                }
                double p_dot_n = point_pos.dot(normal);
                Eigen::Vector3d p_tangent = point_pos - p_dot_n * normal;
                jacobians[1].block<1, 3>(0, 0) = p_tangent.transpose();
                jacobians[1](0, 3) = 1.0;
            }
        } else {
            Eigen::Vector3d p = point_var_->value();
            Eigen::Vector3d n = plane_var_->unit_vector();

            Eigen::Vector3d diff = p - dist_scaling_p0_;
            double r = diff.norm();
            double scale = 1.0 + r / dist_scaling_r0_;
            double dist = plane_var_->distance_from_point(p);

            Eigen::Vector3d dscale_dp = Eigen::Vector3d::Zero();
            if (r > 1e-12) {
                dscale_dp = (1.0 / dist_scaling_r0_) * (diff / r);
            }

            Eigen::Vector3d dr_dp = (n * scale - dist * dscale_dp) / (scale * scale);

            if (point_var_->is_constant()) {
                jacobians[0] = Eigen::MatrixXd();
            } else {
                if (jacobians[0].rows() != size_ || jacobians[0].cols() != 3) {
                    jacobians[0].resize(size_, 3);
                }
                jacobians[0] = dr_dp.transpose();
            }

            if (plane_var_->is_constant()) {
                jacobians[1] = Eigen::MatrixXd();
            } else {
                if (jacobians[1].rows() != size_ || jacobians[1].cols() != 4) {
                    jacobians[1].resize(size_, 4);
                }
                double p_dot_n = p.dot(n);
                Eigen::Vector3d p_tangent = p - p_dot_n * n;
                jacobians[1].block<1, 3>(0, 0) = p_tangent.transpose() / scale;
                jacobians[1](0, 3) = 1.0 / scale;
            }
        }
    }

    std::vector<std::shared_ptr<Variable>> PlaneFactor::variables()
    {
        return {point_var_, plane_var_};
    }

    std::string PlaneFactor::name() const
    {
        return "PlaneFactor(" + point_var_->name() + ", " + plane_var_->name() + ")";
    }

} // namespace factorama
