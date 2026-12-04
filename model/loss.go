package model

import "math"

/* |  ||
   || |_ */

func SquaredLoss(actual float64, expected float64) float64 {
    // square the difference to penalize big errors
    diff := actual - expected
    return diff * diff
}

func DerivativeSquaredLoss(actual float64, expected float64) float64 {
    return 2 * (actual - expected)
}

func NewSquaredLoss() *LossFunction {
	return &LossFunction{SquaredLoss, DerivativeSquaredLoss}
}

func CategoricalCrossEntropyLoss(actual float64, expected float64) float64 {
    clamped := min(max(actual, 1e-15), 1)
    return -expected*math.Log(clamped)
}

func DerivativeCategoricalCrossEntropyLoss(actual float64, expected float64) float64 {
    if expected <= 1e-15 {
        return expected
    }
    clamped := min(max(actual, 1e-15), 1)
    return -expected / clamped
}

func NewCategoricalCrossEntropyLoss() *LossFunction {
	return &LossFunction{CategoricalCrossEntropyLoss, DerivativeCategoricalCrossEntropyLoss}
}