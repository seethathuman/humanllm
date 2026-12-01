package model

import (
	"log"
	"math"
)

// training.go: spicy stuff

func (layer *Layer) SetValues(values []float64) {
    for index, value := range values {
        layer.Nodes[index].Value = value
    }
}

func (node *Node) Compute() float64 {
    // node value = activate(incoming node values * weight + bias)
    node.Value = node.Bias.Bias
    for _, weight := range node.IncomingWeights {
        node.Value += weight.IncomingNode.Value * weight.Weight
    }
    node.Value = node.Transfer.Transfer(node.Value)
    return node.Value
}

func (layer *Layer) Compute() []float64 {
    // compute all nodes for a given layer
    results := make([]float64, len(layer.Nodes))
    for index, node := range layer.Nodes {
        results[index] = node.Compute()
    }
    return results
}

func (model *Model) Compute(values []float64) []float64 {
    model.mutex.Lock()
    // compute all nodes for a given layer
    var results []float64

    for _, layer := range model.Layers {
        if layer.Incoming == nil {
            // first layer does not have incoming weights to Compute
            layer.SetValues(values)
        } else {
            results = layer.Compute()
        }
    }
    model.mutex.Unlock()
    return results
}

/* |  ||
   || |_ */
func Loss(actual float64, expected float64) float64 {
    // square the difference to penalize big errors
    diff := actual - expected
    return diff * diff
}

func (model *Model) SampleLoss(sample TrainingSample) float64 {
    result := model.Compute(sample.Input)
    loss := 0.0
    for index, value := range result {
        loss += Loss(value, sample.Output[index])
    }
    return loss
}

func (model *Model) DatasetLoss(dataset Dataset) float64 {
    loss := 0.0
    for _, sample := range dataset {
        loss += model.SampleLoss(sample)
    }
    if math.IsNaN(loss) {
        model.PrintWeights()
        model.PrintBiases()

        log.Panicf("NaN! loss?")
    }
    return loss / float64(len(dataset))
}

// gradient descent
func (model *Model) ApplyGradients(rate float64) {
    for _, node := range model.Nodes {
        node.Bias.Bias -= Clip(node.Bias.Gradient, 10) * rate
    }
    for _, weight := range model.Weights {
        weight.Weight -= Clip(weight.Gradient, 10) * rate
    }
}


// calculate derivative using forward finite difference
func (model *Model) CalculateGradientsFD(data Dataset, epsilon float64) {
    originalCost := model.DatasetLoss(data)
    for _, node := range model.Nodes {
        if node.Layer.Incoming == nil {
            continue // skip input biases
        }
        originalBias := node.Bias.Bias
        node.Bias.Bias += epsilon
        newCost := model.DatasetLoss(data)
        costDelta := (newCost - originalCost) / epsilon
        node.Bias.Gradient = costDelta
        node.Bias.Bias = originalBias
    }
    for _, weight := range model.Weights {
        originalWeight := weight.Weight
        weight.Weight += epsilon
        newCost := model.DatasetLoss(data)
        costDelta := (newCost - originalCost) / epsilon
        weight.Gradient = costDelta
        weight.Weight = originalWeight
    }
}

func (model *Model) Train(data Dataset, rate float64) {
    model.CalculateGradientsFD(data, 1e-5)
    model.ApplyGradients(rate)
}