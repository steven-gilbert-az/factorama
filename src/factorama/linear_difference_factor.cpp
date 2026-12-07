#include "factorama/linear_difference_factor.hpp"
#include <cmath>
#include <stdexcept>

namespace factorama
{

    LinearDifferenceFactor::LinearDifferenceFactor(int id, Variable *var_1, Variable *var_2,
                                                   const Eigen::VectorXd& expected_delta,
                                                   double sigma, int initial_index)
        : var_1_(var_1)
        , var_2_(var_2)
        , expected_delta_(expected_delta)
        , weight_(1.0 / sigma)
        , initial_index_(initial_index)
        , size_(static_cast<int>(expected_delta.size()))
    {
        id_ = id;
        validate(sigma);
    }

    LinearDifferenceFactor::LinearDifferenceFactor(int id, Variable *var_1, Variable *var_2,
                                                   double sigma, int initial_index, int dim)
        : var_1_(var_1)
        , var_2_(var_2)
        , weight_(1.0 / sigma)
        , initial_index_(initial_index)
        , size_(0)
    {
        id_ = id;
        if (var_1_ == nullptr || var_2_ == nullptr) {
            throw std::invalid_argument("LinearDifferenceFactor: variables cannot be nullptr");
        }
        size_ = (dim < 0) ? (var_1_->size() - initial_index_) : dim;
        if (size_ <= 0) {
            throw std::invalid_argument("LinearDifferenceFactor: dimension must be greater than zero");
        }
        expected_delta_ = Eigen::VectorXd::Zero(size_);
        validate(sigma);
    }

    void LinearDifferenceFactor::validate(double sigma) const
    {
        if (var_1_ == nullptr || var_2_ == nullptr) {
            throw std::invalid_argument("LinearDifferenceFactor: variables cannot be nullptr");
        }
        if (var_1_ == var_2_) {
            throw std::invalid_argument("LinearDifferenceFactor: var_1 and var_2 must be distinct");
        }
        if (size_ <= 0) {
            throw std::invalid_argument("LinearDifferenceFactor: expected_delta must be non-empty");
        }
        if (!expected_delta_.allFinite()) {
            throw std::invalid_argument("LinearDifferenceFactor: expected_delta must be finite");
        }
        if (initial_index_ < 0 || initial_index_ + size_ > var_1_->size() ||
            initial_index_ + size_ > var_2_->size()) {
            throw std::invalid_argument(
                "LinearDifferenceFactor: [initial_index, initial_index + dim) out of variable bounds");
        }
        if (!std::isfinite(sigma) || sigma <= 0.0) {
            throw std::invalid_argument("LinearDifferenceFactor: sigma must be finite and greater than zero");
        }
    }

    Eigen::VectorXd LinearDifferenceFactor::compute_residual() const
    {
        Eigen::VectorXd result(size_);
        compute_residual(result);
        return result;
    }

    void LinearDifferenceFactor::compute_residual(Eigen::Ref<Eigen::VectorXd> result) const
    {
        result = weight_ * ((var_2_->value().segment(initial_index_, size_) -
                             var_1_->value().segment(initial_index_, size_)) -
                            expected_delta_);
    }

    void LinearDifferenceFactor::compute_jacobians(std::vector<Eigen::MatrixXd>& jacobians) const
    {
        ensure_jacobian_count(jacobians, 2);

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
    }

    std::vector<Variable *> LinearDifferenceFactor::variables()
    {
        return {var_1_, var_2_};
    }

    std::string LinearDifferenceFactor::name() const
    {
        return "LinearDifferenceFactor(" + var_1_->name() + ", " + var_2_->name() + ")";
    }

} // namespace factorama
