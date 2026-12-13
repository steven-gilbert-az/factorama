#include "factorama/base_types.hpp"
#include <algorithm>

namespace factorama
{
    namespace
    {
        void validate_square_symmetric(const Eigen::MatrixXd& mat, int expected_dim, const char *method_name)
        {
            if (mat.rows() != expected_dim || mat.cols() != expected_dim) {
                throw std::invalid_argument(
                    std::string("Factor::") + method_name + ": matrix dimensions (" +
                    std::to_string(mat.rows()) + "x" + std::to_string(mat.cols()) +
                    ") do not match residual_size() (" + std::to_string(expected_dim) + ")");
            }
            if (!mat.allFinite()) {
                throw std::invalid_argument(std::string("Factor::") + method_name + ": matrix contains non-finite values");
            }
            const double sym_err = (mat - mat.transpose()).norm();
            if (sym_err > 1e-8 * std::max(1.0, mat.norm())) {
                throw std::invalid_argument(std::string("Factor::") + method_name + ": matrix must be symmetric");
            }
        }
    } // namespace

    void Factor::set_sigma(double sigma)
    {
        if (!std::isfinite(sigma) || sigma <= 0.0) {
            throw std::invalid_argument("Factor::set_sigma: sigma must be finite and > 0");
        }
        noise_weight_ = 1.0 / sigma;
    }

    void Factor::set_sigmas(const Eigen::VectorXd& sigmas)
    {
        const int m = residual_size();
        if (sigmas.size() != m) {
            throw std::invalid_argument(
                "Factor::set_sigmas: vector size (" + std::to_string(sigmas.size()) +
                ") does not match residual_size() (" + std::to_string(m) + ")");
        }
        for (Eigen::Index i = 0; i < sigmas.size(); ++i) {
            if (!std::isfinite(sigmas[i]) || sigmas[i] <= 0.0) {
                throw std::invalid_argument("Factor::set_sigmas: all sigmas must be finite and > 0");
            }
        }
        noise_weight_ = sigmas.cwiseInverse().eval();
    }

    void Factor::set_covariance(const Eigen::MatrixXd& covariance)
    {
        const int m = residual_size();
        validate_square_symmetric(covariance, m, "set_covariance");

        const Eigen::MatrixXd cov_sym = 0.5 * (covariance + covariance.transpose());
        Eigen::LLT<Eigen::MatrixXd> llt(cov_sym);
        if (llt.info() != Eigen::Success) {
            throw std::invalid_argument("Factor::set_covariance: covariance matrix must be positive definite");
        }

        // Sigma = L_cov * L_cov^T  =>  Sigma^-1 = (L_cov^-1)^T * (L_cov^-1)
        Eigen::MatrixXd sqrt_info = llt.matrixL().solve(Eigen::MatrixXd::Identity(m, m));
        if (!sqrt_info.allFinite()) {
            throw std::invalid_argument("Factor::set_covariance: covariance matrix is ill-conditioned");
        }
        noise_weight_ = std::move(sqrt_info);
    }

    void Factor::set_information(const Eigen::MatrixXd& information)
    {
        const int m = residual_size();
        validate_square_symmetric(information, m, "set_information");

        const Eigen::MatrixXd info_sym = 0.5 * (information + information.transpose());
        Eigen::LLT<Eigen::MatrixXd> llt(info_sym);
        if (llt.info() == Eigen::Success) {
            // Lambda = U^T * U  =>  L = U gives L^T L = Lambda
            noise_weight_ = Eigen::MatrixXd(llt.matrixU());
            return;
        }

        // Fallback for positive semi-definite (rank-deficient) information matrices
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(info_sym);
        if (eig.info() != Eigen::Success) {
            throw std::invalid_argument("Factor::set_information: eigendecomposition failed");
        }
        const Eigen::VectorXd& evals = eig.eigenvalues();
        const double max_eval = evals.maxCoeff();
        const double min_eval = evals.minCoeff();
        if (min_eval < -1e-9 * std::max(1.0, std::abs(max_eval))) {
            throw std::invalid_argument("Factor::set_information: information matrix must be positive semi-definite");
        }
        const Eigen::VectorXd sqrt_evals = evals.cwiseMax(0.0).cwiseSqrt();
        Eigen::MatrixXd sqrt_info = sqrt_evals.asDiagonal() * eig.eigenvectors().transpose();
        noise_weight_ = std::move(sqrt_info);
    }

    void Factor::set_sqrt_information(const Eigen::MatrixXd& sqrt_info)
    {
        const int m = residual_size();
        if (sqrt_info.rows() != m || sqrt_info.cols() != m) {
            throw std::invalid_argument(
                "Factor::set_sqrt_information: matrix dimensions (" +
                std::to_string(sqrt_info.rows()) + "x" + std::to_string(sqrt_info.cols()) +
                ") do not match residual_size() (" + std::to_string(m) + ")");
        }
        if (!sqrt_info.allFinite()) {
            throw std::invalid_argument("Factor::set_sqrt_information: matrix contains non-finite values");
        }
        noise_weight_ = sqrt_info;
    }
} // namespace factorama
