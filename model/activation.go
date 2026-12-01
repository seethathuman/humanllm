package model

import "math"

func LeakyRelu(value float64) float64 {
    if value > 0 {
        return value * 1
    }
    return value * 0.1
}

func DerivativeLeakyRelu(value float64) float64 {
    if value > 0 {
        return 1
    }
    return 0.1
}

func NewLeakyRelu() *TransferFunction {
    return &TransferFunction{LeakyRelu, DerivativeLeakyRelu}
}

func Sigmoid(value float64) float64 {
	return 1.0 / (1.0 + math.Exp(-value))
}

func DerivativeSigmoid(value float64) float64 {
	s := Sigmoid(value)
	return s * (1.0 - s)
}

func NewSigmoid() *TransferFunction {
	return &TransferFunction{Sigmoid, DerivativeSigmoid}
}

func Clip(value float64, clip float64) float64{
    return math.Max(math.Min(value, clip), -clip)
}