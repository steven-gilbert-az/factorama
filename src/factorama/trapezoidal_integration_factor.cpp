#include "factorama/trapezoidal_integration_factor.hpp"
#include <cmath>
#include <stdexcept>

namespace factorama
{

    TrapezoidalIntegrationFactor::TrapezoidalIntegrationFactor(int id, Variable *var_1, Variable *var_2,
                                                               Variable *vel_1, Variable *vel_2,
                                                               double dt, double sigma, int initial_index)
        : var_1_(var_1)
        , var_2_(var_2)
        , vel_1_(vel_1)
        , vel_2_(vel_2)
        , dt_(dt)
        , weight_(1.0 / sigma)
        , initial_index_(initial_index)
        , size_(vel_1 ? vel_1->size() : 0)
    {
        id_ = id;
        if (var_1_ == nullptr || var_2_ == nullptr || vel_1_ == nullptr || vel_2_ == nullptr) {
            throw std::invalid_argument("TrapezoidalIntegrationFactor: variables cannot be nullptr");
        }
        if (var_1_ == var_2_ || vel_1_ == vel_2_ || var_1_ == vel_1_ || var_1_ == vel_2_ ||
            var_2_ == vel_1_ || var_2_ == vel_2_) {
            throw std::invalid_argument("TrapezoidalIntegrationFactor: all four variables must be distinct");
        }
        if (vel_1_->size() <= 0 || vel_1_->size() != vel_2_->size()) {
            throw std::invalid_argument("TrapezoidalIntegrationFactor: velocity variable size mismatch");
        }
        if (initial_index_ < 0 || initial_index_ + size_ > var_1_->size() ||
            initial_index_ + size_ > var_2_->size()) {
            throw std::invalid_argument(
                "TrapezoidalIntegrationFactor: [initial_index, initial_index + dim) out of variable bounds");
        }
        if (!std::isfinite(dt_) || dt_ <= 0.0) {
            throw std::invalid_argument("TrapezoidalIntegrationFactor: dt must be finite and greater than zero");
        }
        if (!std::isfinite(sigma) || sigma <= 0.0) {
            throw std::invalid_argument("TrapezoidalIntegrationFactor: sigma must be finite and greater than zero");
        }
    }

    Eigen::VectorXd TrapezoidalIntegrationFactor::compute_residual() const
    {
        Eigen::VectorXd result(size_);
        compute_residual(result);
        return result;
    }

    void TrapezoidalIntegrationFactor::compute_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        result = weight_ * ((var_2_->value().segment(initial_index_, size_) -
                             var_1_->value().segment(initial_index_, size_)) -
                            (0.5 * dt_) * (vel_1_->value() + vel_2_->value()));
    }

    void TrapezoidalIntegrationFactor::compute_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 4);

        if (var_1_->is_constant()) {
            jacobians[0] = Eigen::MatrixXd();
        } else {
            if (jacobians[0].rows() != size_ || jacobians[0].cols() != var_1_->size()) {
                jacobians[0].resize(size_, var_1_->size());
            }
            jacobians[0].setZero();
            jacobians[0].block(0, initial_index_, size_, size_).diagonal().setConstant(-weight_);
        }

        if (var_2_->is_constant()) {
            jacobians[1] = Eigen::MatrixXd();
        } else {
            if (jacobians[1].rows() != size_ || jacobians[1].cols() != var_2_->size()) {
                jacobians[1].resize(size_, var_2_->size());
            }
            jacobians[1].setZero();
            jacobians[1].block(0, initial_index_, size_, size_).diagonal().setConstant(weight_);
        }

        const double vel_coeff = -0.5 * weight_ * dt_;

        if (vel_1_->is_constant()) {
            jacobians[2] = Eigen::MatrixXd();
        } else {
            if (jacobians[2].rows() != size_ || jacobians[2].cols() != size_) {
                jacobians[2].resize(size_, size_);
            }
            jacobians[2].setZero();
            jacobians[2].diagonal().setConstant(vel_coeff);
        }

        if (vel_2_->is_constant()) {
            jacobians[3] = Eigen::MatrixXd();
        } else {
            if (jacobians[3].rows() != size_ || jacobians[3].cols() != size_) {
                jacobians[3].resize(size_, size_);
            }
            jacobians[3].setZero();
            jacobians[3].diagonal().setConstant(vel_coeff);
        }
    }

    std::vector<Variable *> TrapezoidalIntegrationFactor::variables()
    {
        return {var_1_, var_2_, vel_1_, vel_2_};
    }

    std::string TrapezoidalIntegrationFactor::name() const
    {
        return "TrapezoidalIntegrationFactor(" + var_1_->name() + ", " + var_2_->name() + ")";
    }

} // namespace factorama
