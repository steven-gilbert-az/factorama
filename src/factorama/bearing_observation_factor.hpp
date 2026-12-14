#pragma once
#include "factorama/base_types.hpp"
#include "factorama/pose_variable.hpp"
#include "factorama/position_variable.hpp"
#include <memory>

namespace factorama
{

    /**
     * @brief Bearing observation factor for camera measurements
     *
     * Represents directional measurements from cameras to 3D landmarks. The factor
     * constrains the predicted bearing (from camera pose to landmark) to match
     * the observed bearing direction in the camera frame.
     *
     * @code
     * Eigen::Vector3d bearing_vector(0.0, 0.0, 1.0);
     * double bearing_sigma = 0.1;
     * auto bearing_factor = std::make_shared<BearingObservationFactor>(
     *     factor_id++, camera_pose, landmark, bearing_vector, bearing_sigma);
     * @endcode
     */
    class BearingObservationFactor final : public Factor
    {
        static constexpr double MIN_DISTANCE_FROM_CAMERA = 1e-9;

    public:
        /**
         * @brief Construct bearing observation factor
         * @param id Unique factor identifier
         * @param pose_var Camera pose variable
         * @param landmark_var 3D landmark variable
         * @param bearing_C_observed Unit bearing vector in camera frame
         * @param angle_sigma Standard deviation of angular measurement (radians)
         */
        BearingObservationFactor(int id, std::shared_ptr<PoseVariable> pose_var, std::shared_ptr<PositionVariable> landmark_var,
                                 const Eigen::Vector3d& bearing_C_observed, double angle_sigma = 1.0)
            : pose_var_(pose_var)
            , landmark_var_(landmark_var)
            , bearing_C_obs_(bearing_C_observed.normalized())
            , size_(3)
        {
            id_ = id;
            assert(pose_var != nullptr && "pose_var cannot be nullptr");
            assert(landmark_var != nullptr && "landmark_var cannot be nullptr");
            set_sigma(angle_sigma);
        }

        int residual_size() const override { return size_; }

        std::vector<std::shared_ptr<Variable>> variables() override { return {pose_var_, landmark_var_}; }

        Eigen::Vector3d bearing_C_obs() const { return bearing_C_obs_; }

        FactorType::FactorTypeEnum type() const override { return FactorType::bearing_observation; }

    protected:
        void compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const override
        {
            Eigen::Vector3d pos_W = landmark_var_->pos_W();
            Eigen::Vector3d pos_W_cam = pose_var_->pos_W();
            Eigen::Matrix3d dcm_CW = pose_var_->dcm_CW();

            Eigen::Vector3d delta_W = pos_W - pos_W_cam;
            Eigen::Vector3d bearing_C_pred = (dcm_CW * delta_W).normalized();

            result = bearing_C_pred - bearing_C_obs_;
        }

        void compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians_out) const override;

    private:
        std::shared_ptr<PoseVariable> pose_var_;
        std::shared_ptr<PositionVariable> landmark_var_;
        Eigen::Vector3d bearing_C_obs_;
        int size_;
    };
} // namespace factorama
