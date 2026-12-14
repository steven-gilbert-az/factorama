#pragma once
#include <cassert>
#include "factorama/base_types.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/random_utils.hpp"

namespace factorama
{

    /**
     * @brief Prior constraint on camera position
     *
     * Applies a prior constraint to the position component of a PoseVariable.
     * Useful for anchoring poses or incorporating GPS measurements.
     *
     * @code
     * double position_sigma = 0.5;
     * auto pose_position_prior = std::make_shared<PosePositionPriorFactor>(
     *     factor_id++, camera_pose, Eigen::Vector3d::Zero(), position_sigma);
     * @endcode
     */
    class PosePositionPriorFactor final : public Factor
    {
    public:
        PosePositionPriorFactor(int id, std::shared_ptr<PoseVariable> pose, const Eigen::Vector3d& pos_prior, double sigma = 1.0);

        int residual_size() const override { return size_; }
        FactorType::FactorTypeEnum type() const override { return FactorType::pose_position_prior; }

        std::vector<std::shared_ptr<Variable>> variables() override;
        std::string name() const override;

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<PoseVariable> pose_;
        Eigen::Vector3d pos_prior_;
        int size_ = 3;
    };

    /**
     * @brief Prior constraint on camera orientation
     *
     * Applies a prior constraint to the rotation component of a PoseVariable.
     * Useful for incorporating IMU measurements or known orientations.
     *
     * @code
     * double orientation_sigma = 0.1;
     * auto pose_orientation_prior = std::make_shared<PoseOrientationPriorFactor>(
     *     factor_id++, camera_pose, Eigen::Matrix3d::Identity(), orientation_sigma);
     * @endcode
     */
    class PoseOrientationPriorFactor final : public Factor
    {
    public:
        PoseOrientationPriorFactor(int id, std::shared_ptr<PoseVariable> pose, const Eigen::Matrix3d& dcm_CW_prior, double sigma = 1.0);

        int residual_size() const override { return size_; }
        FactorType::FactorTypeEnum type() const override { return FactorType::pose_orientation_prior; }

        std::vector<std::shared_ptr<Variable>> variables() override;
        std::string name() const override;

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<PoseVariable> pose_;
        Eigen::Vector3d rot_CW_prior_;
        int size_ = 3;
    };

    /**
     * @brief Combined 6-DOF prior constraint on camera pose (position + orientation)
     *
     * Residual ordering matches PoseVariable: [pos_W - pos_prior (3); LogMapSO3(dcm_CW * dcm_CW_prior^T) (3)].
     * Supports diagonal (position_sigma, angle_sigma) by default and full 6x6 covariance/information via Factor::set_covariance().
     */
    class PosePriorFactor final : public Factor
    {
    public:
        PosePriorFactor(int id, std::shared_ptr<PoseVariable> pose, const Eigen::Vector3d& pos_prior,
                        const Eigen::Matrix3d& dcm_CW_prior, double position_sigma = 1.0,
                        double angle_sigma = 1.0);

        PosePriorFactor(int id, std::shared_ptr<PoseVariable> pose, const Eigen::Matrix<double, 6, 1>& pose_CW_prior,
                        double position_sigma = 1.0, double angle_sigma = 1.0);

        int residual_size() const override { return size_; }
        FactorType::FactorTypeEnum type() const override { return FactorType::pose_prior; }

        std::vector<std::shared_ptr<Variable>> variables() override;
        std::string name() const override;

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override;
        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const override;

    private:
        std::shared_ptr<PoseVariable> pose_;
        Eigen::Vector3d pos_prior_;
        Eigen::Matrix3d dcm_CW_prior_;
        int size_ = 6;
    };

} // namespace factorama
