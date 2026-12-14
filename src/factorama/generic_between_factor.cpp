#include "generic_between_factor.hpp"
#include <cassert>

namespace factorama
{

    GenericBetweenFactor::GenericBetweenFactor(int id, std::shared_ptr<Variable> var_a, std::shared_ptr<Variable> var_b, std::shared_ptr<Variable> measured_diff,
                                               double sigma)
        : var_a_(var_a)
        , var_b_(var_b)
        , measured_diff_(measured_diff)
        , size_(measured_diff ? measured_diff->size() : 0)
    {
        id_ = id;
        assert(var_a != nullptr && "var_a cannot be nullptr");
        assert(var_b != nullptr && "var_b cannot be nullptr");
        assert(measured_diff != nullptr && "measured_diff cannot be nullptr");
        assert(var_a_->size() == var_b_->size() && "BetweenFactor: variable size mismatch");
        assert(var_a_->size() == measured_diff_->size() && "BetweenFactor: measured_diff size mismatch");
        set_sigma(sigma);
    }

    void GenericBetweenFactor::compute_raw_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        Eigen::VectorXd diff = var_b_->value() - var_a_->value();
        result = diff - measured_diff_->value();
    }

    void GenericBetweenFactor::compute_raw_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 3);

        if (var_a_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != size_) {
                jacobians[0].resize(size_, size_);
            }
            jacobians[0].setZero();
            jacobians[0].diagonal().array() = -1.0;
        }

        if (var_b_->is_constant()) {
            jacobians[1] = Eigen::MatrixXd();
        } else {
            if (jacobians[1].rows() != size_ || jacobians[1].cols() != size_) {
                jacobians[1].resize(size_, size_);
            }
            jacobians[1].setIdentity();
        }

        if (measured_diff_->is_constant()) {
            jacobians[2] = Eigen::MatrixXd();
        } else {
            if (jacobians[2].rows() != size_ || jacobians[2].cols() != size_) {
                jacobians[2].resize(size_, size_);
            }
            jacobians[2].setZero();
            jacobians[2].diagonal().array() = -1.0;
        }
    }

    std::vector<std::shared_ptr<Variable>> GenericBetweenFactor::variables()
    {
        return {var_a_, var_b_, measured_diff_};
    }

    std::string GenericBetweenFactor::name() const
    {
        return "GenericBetweenFactor(" + var_a_->name() + ", " + var_b_->name() + ", " + measured_diff_->name() + ")";
    }

} // namespace factorama
