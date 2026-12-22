#ifndef METRICS_H_
#define METRICS_H_

#include "definitions.hpp"
#include "metrics.hpp"

template <int _RANK>
TYPE accuracy(const Tensor<_RANK> &REAL, const Tensor<_RANK> &PRED)
{

    const auto compare = [](Eigen::DenseIndex a, Eigen::DenseIndex b) {
        return static_cast<TYPE>(a == b);
    };

    Eigen::Tensor<Eigen::DenseIndex, _RANK - 1> REAL_MAX = REAL.argmax(_RANK - 1);
    Eigen::Tensor<Eigen::DenseIndex, _RANK - 1> PRED_MAX = PRED.argmax(_RANK - 1);

    auto diff = REAL_MAX.binaryExpr(PRED_MAX, compare);

    Tensor_0D mean = diff.mean();

    TYPE result = mean(0) * TYPE(100.);

    return result;
}

template <int _RANK>
int count_success(const Tensor<_RANK> &REAL, const Tensor<_RANK> &PRED)
{

    const auto compare = [](Eigen::DenseIndex a, Eigen::DenseIndex b) {
        return static_cast<int>(a == b);
    };

    Eigen::Tensor<Eigen::DenseIndex, _RANK - 1> REAL_MAX = REAL.argmax(_RANK - 1);
    Eigen::Tensor<Eigen::DenseIndex, _RANK - 1> PRED_MAX = PRED.argmax(_RANK - 1);

    auto diff = REAL_MAX.binaryExpr(PRED_MAX, compare);

    Eigen::Tensor<int, 0> summup = diff.sum();

    int result = summup(0);

    return result;
}

#endif