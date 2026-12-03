package model

import (
	_ "log"
	"math"
	"slices"
	"sync"
	"sync/atomic"
)

// training.go: spicy stuff

func (layer *Layer) SetValues(values []float64) {
    for index, value := range values {
        layer.Nodes[index].Value = value
    }
}

func (node *Node) Compute() {
    // node value = activate(incoming node values * weight + bias)
    node.Input = node.Bias.Bias
    for _, weight := range node.IncomingWeights {
        node.Input += weight.IncomingNode.Value * weight.Weight
    }
}

func (layer *Layer) computeAsync(counter *atomic.Int32, wg *sync.WaitGroup) {
    defer wg.Done()
    for {
        index := counter.Add(- 1)
        if index < 0 { break } // no nodes left
        
        node := layer.Nodes[index]
        node.Input = node.Bias.Bias
        for _, weight := range node.IncomingWeights {
            node.Input += weight.IncomingNode.Value * weight.Weight
        }
        node.Layer.Transfer.Transfer(node)
    }
}

func (layer *Layer) ComputeAsync() []float64 {
    // compute all nodes for a given layer
    index := atomic.Int32{}
    wg := &sync.WaitGroup{}
    
    index.Store(int32(len(layer.Nodes)))
    wg.Add(16)
    for range 16 {
        go layer.computeAsync(&index, wg)
    }
    wg.Wait()
    results := make([]float64, len(layer.Nodes))
    for index, node := range layer.Nodes {
        node.Layer.Transfer.Transfer(node)
        results[index] = node.Value
    }
    return results
}

func (layer *Layer) Compute() []float64 {
    // compute all nodes for a given layer
    results := make([]float64, len(layer.Nodes))
    for _, node := range layer.Nodes {
        node.Compute()
    }
    for index, node := range layer.Nodes {
        node.Layer.Transfer.Transfer(node)
        results[index] = node.Value
    }
    return results
}

func (model *Model) Compute(values []float64) []float64 {
    model.mutex.Lock()
    defer model.mutex.Unlock()
    if len(values) != len(model.Layers[0].Nodes) { return []float64{} }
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
    diff := actual - expected
    return diff * diff
}

func LossDerivative(actual float64, expected float64) float64 {
    return 2 * (actual - expected)
}

func (model *Model) SampleLoss(sample TrainingSample) float64 {
    if len(sample.Input) != len(model.Layers[0].Nodes) { return math.NaN() }
    if len(sample.Output) != len(model.Layers[len(model.Layers)-1].Nodes) { return math.Inf(1) }
    result := model.Compute(sample.Input)
    loss := 0.0
    for index, value := range result {
        loss += Loss(value, sample.Output[index])
    }
    return loss
}

func (model *Model) DatasetLoss(dataset Dataset) float64 {
    loss := 0.0
    for _, sample := range dataset.Samples {
        loss += model.SampleLoss(sample)
    }
//    if math.IsNaN(loss) {
//        model.PrintWeights()
//        model.PrintBiases()
//
//        log.Panicf("NaN! loss?")
//    }
    return loss / float64(len(dataset.Samples))
}

// reset gradients
func (model *Model) ResetGradients() {
    for _, weight := range model.Weights {
        weight.Gradient = 0
    }
    for _, node := range model.Nodes {
        node.Bias.Gradient = 0
    }
}

func (model *Model) SumWeights() float64{
    decay := 0.0
    for _, weight := range model.Weights {
        decay += weight.Weight * weight.Weight
    }
    return decay
}

// calculate partial derivatives used in backpropogation
func (model *Model) SampleCalculateDeltas(sample TrainingSample) {
    model.Compute(sample.Input)
    model.mutex.Lock()
    defer model.mutex.Unlock()
    // output layer deltas
    for index, node := range model.Layers[len(model.Layers)-1].Nodes {
        costDerivative := LossDerivative(node.Value, sample.Output[index])
        activationDerivative := node.Layer.Transfer.Derivative(node)

        node.Delta = activationDerivative * costDerivative
    }
    // hidden layers: propogate deltas backwards
    for _, layer := range slices.Backward(model.Layers[1:len(model.Layers)-1]) {
        for _, node := range layer.Nodes {
            // delta = sum of outgoing weights * outgoing node deltas
            node.Delta = 0
            for _, weight := range node.OutgoingWeights {
                node.Delta += weight.OutgoingNode.Delta * weight.Weight
            }
            node.Delta *= node.Layer.Transfer.Derivative(node)
        }
    }
}

// calculate derivatives using the chain rule, accumulate for averaging across many training samples
func (model *Model) AccumulateGradients(sample TrainingSample, total float64) {
    model.SampleCalculateDeltas(sample)

    for _, weight := range model.Weights {
        costDerivative := weight.IncomingNode.Value * weight.OutgoingNode.Delta
        weight.Gradient += costDerivative / total
    }
    for _, node := range model.Nodes {
        if node.Layer.Incoming == nil {
            continue // skip input nodes
        }
        costDerivative := node.Delta
        node.Bias.Gradient += costDerivative / total
    }
}

func (model *Model) CalculateGradientsBP(data Dataset) {
    model.ResetGradients()
    for _, sample := range data.Samples {
        if len(sample.Input) != len(model.Layers[0].Nodes) { return  }
        if len(sample.Output) != len(model.Layers[len(model.Layers)-1].Nodes) { return }
        model.AccumulateGradients(sample, float64((len(data.Samples))))
    }
}

// calculate derivatives using forward finite difference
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

// gradient descent
func (model *Model) ApplyGradients(rate float64) {
    for _, node := range model.Nodes {
        if node.Layer.Incoming == nil { continue } // skip biases for first layer
        node.Bias.Bias -= Clip(node.Bias.Gradient, 10) * rate
    }
    for _, weight := range model.Weights {
        // add weight decay to reduce overfitting
        weight.Weight -= (Clip(weight.Gradient, 10) + 5e-3 * weight.Weight) * rate
    }
}

func (model *Model) Train(data Dataset, rate float64) {
    model.CalculateGradientsBP(data)
    model.ApplyGradients(rate)
}