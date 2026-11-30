package model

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