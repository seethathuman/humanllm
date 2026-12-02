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

func SiLU(value float64) float64 {
	return value * Sigmoid(value)
}

func DerivativeSiLU(value float64) float64 {
	return Sigmoid(value) * (1.0 + value - SiLU(value))
}

func NewSiLU() *TransferFunction {
	return &TransferFunction{SiLU, DerivativeSiLU}
}

func ELU(value float64) float64 {
	if value > 0 {
        return value * 1
    }
    return value * (math.Exp(value) - 1)
}

func DerivativeELU(value float64) float64 {
	if value > 0 {
        return 1
    }
    return value * math.Exp(value)
}

func NewELU() *TransferFunction {
	return &TransferFunction{ELU, DerivativeELU}
}

func Clip(value float64, clip float64) float64{
    return math.Max(math.Min(value, clip), -clip)
}