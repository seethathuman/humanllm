package model

import (
	"math"
	"math/rand"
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
    return results
}

/* |  ||
   || |_ */
func Loss(actual float64, expected float64) float64 {
    // square the difference to penalize big errors
    return math.Pow(actual - expected, 2)
}

func (model *Model) SampleLoss(sample TrainingSample) float64 {
    result := model.Compute(sample.Input)
    loss := 0.0
    for index, value := range result {
        loss += Loss(value, sample.Output[index])
    }
    return loss
}

func (model *Model) DatasetLoss(dataset Dataset, count int) float64 {
    var disableRandom bool
    if count < 0 || count >= len(dataset) {
        count = len(dataset)
        disableRandom = true
    }
    loss := 0.0
    for index := range count {
        var sample TrainingSample
        if disableRandom {
            sample = dataset[index]
        } else {
            sample = dataset[rand.Intn(len(dataset))]
        }
        loss += model.SampleLoss(sample)
    }
    return loss / float64(count)
}

// gradient descent
func (model *Model) ApplyGradients(rate float64) {

}

func (model *Model) Train() {

}