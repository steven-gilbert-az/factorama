#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include "factorama/base_types.hpp"
#include "factorama/random_utils.hpp"

namespace factorama
{
    /**
     * @brief 7-DOF 3D similarity transform variable (translation + SO(3) rotation + log-scale)
     *
     * Maps points from frame B into frame A as:
     *   p_A = scale * dcm_AB * p_B + translation
     *
     * State vector layout (size 7), matching PoseVariable's [pos (0..2), rot (3..5)] prefix:
     *   [tx, ty, tz, rx, ry, rz, log_scale]
     *
     * Increments apply:
     *   translation += dx[0..2]
     *   dcm_AB_new   = ExpMapSO3(dx[3..5]) * dcm_AB   (left perturbation, matching PoseVariable & RotationVariable)
     *   log_scale   += dx[6]                          (so scale_new = scale * exp(dx[6]) > 0 always)
     */
    class SimilarityTransformVariable final : public Variable
    {
    public:
        /**
         * @brief Construct from 7-element state vector [tx, ty, tz, rx, ry, rz, log_scale]
         */
        SimilarityTransformVariable(int id, const Eigen::Matrix<double, 7, 1>& vec_init);

        /**
         * @brief Construct from translation (origin of B in A), DCM (B -> A), and positive scale
         */
        SimilarityTransformVariable(int id, const Eigen::Vector3d& translation,
                                    const Eigen::Matrix3d& dcm_AB, double scale = 1.0);

        int size() const override { return 7; }
        const Eigen::VectorXd& value() const override { return value_; }
        VariableType::VariableTypeEnum type() const override { return VariableType::similarity_transform; }

        Eigen::Vector3d translation() const { return value_.segment<3>(0); }
        Eigen::Vector3d rot_AB() const { return value_.segment<3>(3); }
        const Eigen::Matrix3d& dcm_AB() const { return dcm_AB_; }
        const Eigen::Matrix3d& rotation() const { return dcm_AB_; }
        double log_scale() const { return value_[6]; }
        double scale() const { return std::exp(value_[6]); }

        Eigen::Vector3d apply(const Eigen::Vector3d& p_B) const
        {
            return scale() * (dcm_AB_ * p_B) + translation();
        }

        void set_translation(const Eigen::Vector3d& t);
        void set_dcm_AB(const Eigen::Matrix3d& dcm_AB);
        void set_scale(double scale);
        void set_log_scale(double log_scale);

        void set_value_from_vector(const Eigen::VectorXd& x) override;
        void apply_increment(const Eigen::VectorXd& dx) override;
        Eigen::VectorXd difference_from(const Variable& reference) const override;
        void print(std::ostream& os = std::cout) const override;
        std::shared_ptr<Variable> clone() const override;

    private:
        void recompute_dcm();

        Eigen::VectorXd value_; // [tx, ty, tz, rx, ry, rz, log_scale]
        Eigen::Matrix3d dcm_AB_;
    };
} // namespace factorama
