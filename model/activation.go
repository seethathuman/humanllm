package model

import "math"

func LeakyRelu(node *Node) {
    if node.Input > 0 {
        node.Value = node.Input
    } else {
        node.Value = node.Input * 0.1
    }
}

func DerivativeLeakyRelu(node *Node) float64 {
    if node.Input > 0 {
        return 1
    }
    return  0.1
}

func NewLeakyRelu() *TransferFunction {
    return &TransferFunction{LeakyRelu, DerivativeLeakyRelu, false}
}

func Sigmoid(node *Node) {
	node.Value = 1.0 / (1.0 + math.Exp(-node.Input))
}

func DerivativeSigmoid(node *Node) float64 {
	return node.Value * (1.0 - node.Value)
}

func NewSigmoid() *TransferFunction {
	return &TransferFunction{Sigmoid, DerivativeSigmoid, false}
}

func SiLU(node *Node) {
	node.Value = node.Input * 1.0 / (1.0 + math.Exp(-node.Input))
}

func DerivativeSiLU(node *Node) float64 {
    s := 1.0 / (1.0 + math.Exp(-node.Input))
	return s * (1.0 + node.Input*(1.0-s))
}

func NewSiLU() *TransferFunction {
	return &TransferFunction{SiLU, DerivativeSiLU, false}
}

func ELU(node *Node) {
	if node.Input > 0 {
        node.Value = node.Input
    } else {
        node.Value = math.Exp(node.Input) - 1
    }
}

func DerivativeELU(node *Node) float64 {
	if node.Input > 0 {
        return 1
    }
    return node.Value + 1
}

// Takes a layer, and returns a layer of activations (vector function)
func SoftMax(node *Node) {
    // Find max input for numerical stability
    maxInput := -math.MaxFloat64
    for _, other := range node.Layer.Nodes {
        maxInput = max(maxInput, other.Input)
    }
    sum := 0.0
    for _, other := range node.Layer.Nodes {
        other.Value = math.Exp(other.Input - maxInput)
        sum += other.Value
    }
    for _, other := range node.Layer.Nodes {
        other.Value /= sum
    }
}

func DerivativeSoftMax(node *Node) float64 {
    return node.Value * (1 - node.Value)
}

func NewSoftMax() *TransferFunction {
	return &TransferFunction{SoftMax, DerivativeSoftMax, true}
}

func NewELU() *TransferFunction {
	return &TransferFunction{ELU, DerivativeELU, false}
}

func Clip(value float64, clip float64) float64{
    return max(min(value, clip), -clip)
}