#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <Eigen/Dense>

namespace factorama
{
    /**
     * @brief Robust loss applied to a factor's residual block.
     *
     * Losses are written as rho(s) where s = ||r||^2 and normalized so rho(s) = s
     * for residuals in the quadratic region. The linearizer scales both the residual
     * and its Jacobian by sqrt(rho'(s)).
     */
    class ResidualKernel
    {
    public:
        virtual ~ResidualKernel() = default;

        /// rho'(s): IRLS weight for a residual block with squared norm s.
        virtual double weight(double squared_norm) const = 0;

        /// rho(s): robust cost for a residual block with squared norm s.
        virtual double cost(double squared_norm) const = 0;
    };

    /**
     * @brief Huber loss: quadratic for ||r|| <= delta, linear beyond.
     *
     * rho(s) = s                     if ||r|| <= delta
     * rho(s) = 2*delta*||r|| - delta^2 otherwise
     */
    class HuberKernel : public ResidualKernel
    {
    private:
        double delta_;

    public:
        explicit HuberKernel(double delta)
            : delta_(delta)
        {
            if (!(delta > 0.0)) {
                throw std::invalid_argument("HuberKernel delta must be greater than zero");
            }
        }

        double weight(double squared_norm) const override
        {
            const double norm = std::sqrt(std::max(0.0, squared_norm));
            return (norm <= delta_) ? 1.0 : delta_ / norm;
        }

        double cost(double squared_norm) const override
        {
            const double norm = std::sqrt(std::max(0.0, squared_norm));
            return (norm <= delta_) ? squared_norm : 2.0 * delta_ * norm - delta_ * delta_;
        }

        double delta() const { return delta_; }
    };

} // namespace factorama
