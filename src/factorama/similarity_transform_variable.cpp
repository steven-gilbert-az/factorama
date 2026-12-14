#include "factorama/similarity_transform_variable.hpp"
#include <iomanip>

namespace factorama
{
    SimilarityTransformVariable::SimilarityTransformVariable(int id, const Eigen::Matrix<double, 7, 1>& vec_init)
        : value_(vec_init)
    {
        id_ = id;
        if (!vec_init.allFinite()) {
            throw std::invalid_argument("SimilarityTransformVariable: initial vector must be finite");
        }
        recompute_dcm();
    }

    SimilarityTransformVariable::SimilarityTransformVariable(int id, const Eigen::Vector3d& translation,
                                                             const Eigen::Matrix3d& dcm_AB, double scale)
        : value_(Eigen::VectorXd::Zero(7))
    {
        id_ = id;
        if (!translation.allFinite() || !dcm_AB.allFinite()) {
            throw std::invalid_argument("SimilarityTransformVariable: translation and rotation must be finite");
        }
        if (!std::isfinite(scale) || scale <= 0.0) {
            throw std::invalid_argument("SimilarityTransformVariable: scale must be finite and > 0");
        }
        value_.segment<3>(0) = translation;
        value_.segment<3>(3) = LogMapSO3(dcm_AB);
        value_[6] = std::log(scale);
        dcm_AB_ = ExpMapSO3(value_.segment<3>(3));
    }

    void SimilarityTransformVariable::set_translation(const Eigen::Vector3d& t)
    {
        value_.segment<3>(0) = t;
    }

    void SimilarityTransformVariable::set_dcm_AB(const Eigen::Matrix3d& dcm_AB)
    {
        value_.segment<3>(3) = LogMapSO3(dcm_AB);
        recompute_dcm();
    }

    void SimilarityTransformVariable::set_scale(double scale)
    {
        if (!std::isfinite(scale) || scale <= 0.0) {
            throw std::invalid_argument("SimilarityTransformVariable::set_scale: scale must be finite and > 0");
        }
        value_[6] = std::log(scale);
    }

    void SimilarityTransformVariable::set_log_scale(double log_scale)
    {
        if (!std::isfinite(log_scale)) {
            throw std::invalid_argument("SimilarityTransformVariable::set_log_scale: log_scale must be finite");
        }
        value_[6] = log_scale;
    }

    void SimilarityTransformVariable::set_value_from_vector(const Eigen::VectorXd& x)
    {
        if (x.size() != size()) {
            throw std::runtime_error("SimilarityTransformVariable::set_value_from_vector(): size mismatch");
        }
        value_ = x;
        recompute_dcm();
    }

    void SimilarityTransformVariable::apply_increment(const Eigen::VectorXd& dx)
    {
        if (dx.size() != size()) {
            throw std::runtime_error("SimilarityTransformVariable::apply_increment(): size mismatch");
        }
        value_.segment<3>(0) += dx.segment<3>(0);
        const Eigen::Matrix3d R_new = ExpMapSO3(dx.segment<3>(3)) * dcm_AB_;
        value_.segment<3>(3) = LogMapSO3(R_new);
        value_[6] += dx[6];
        recompute_dcm();
    }

    Eigen::VectorXd SimilarityTransformVariable::difference_from(const Variable& reference) const
    {
        const auto *ref = dynamic_cast<const SimilarityTransformVariable *>(&reference);
        if (ref == nullptr) {
            throw std::runtime_error(
                "SimilarityTransformVariable::difference_from(): reference must be a SimilarityTransformVariable");
        }
        Eigen::VectorXd dx(7);
        dx.segment<3>(0) = translation() - ref->translation();
        dx.segment<3>(3) = LogMapSO3(dcm_AB_ * ref->dcm_AB_.transpose());
        dx[6] = log_scale() - ref->log_scale();
        return dx;
    }

    void SimilarityTransformVariable::recompute_dcm()
    {
        dcm_AB_ = ExpMapSO3(value_.segment<3>(3));
    }

    void SimilarityTransformVariable::print(std::ostream& os) const
    {
        os << name() << ":\n"
           << "  translation = " << translation().transpose() << "\n"
           << "  rot_AB      = " << rot_AB().transpose() << "\n"
           << "  scale       = " << scale() << " (log_scale = " << log_scale() << ")\n";
    }

    std::shared_ptr<Variable> SimilarityTransformVariable::clone() const
    {
        Eigen::Matrix<double, 7, 1> v = value_;
        auto copy = std::make_shared<SimilarityTransformVariable>(id_, v);
        copy->set_constant(is_constant_);
        return copy;
    }
} // namespace factorama
