package model

import (
	"fmt"
	"math/rand"
	"sync"
)

// model.go: useful classes

type Bias struct {
    Bias float64

    // runtime
    Gradient float64
}

type Weight struct {
    Weight float64
    IncomingNode *Node
    OutgoingNode *Node

    // runtime
    Gradient float64
}

type Node struct {
    Bias *Bias
    Layer *Layer
    Transfer *TransferFunction // transfer function for incoming weights
    IncomingWeights []*Weight
    OutgoingWeights []*Weight

    // runtime values
    Input float64
    Value float64
    Delta float64
}

type Layer struct {
    Nodes []*Node
    Incoming *Layer
    Outgoing *Layer
}

type Model struct {
    Layers []*Layer
    Nodes []*Node
    Weights []*Weight
    mutex sync.Mutex
}

type TransferFunction struct {
    Transfer func(float64) float64
    Derivative func(float64) float64
}

func NewModel(nodeCounts []int, transfers []*TransferFunction) *Model {
    model := &Model{}

    var incomingLayer *Layer
    // Populate Layer
    for layerIndex, nodeCount := range nodeCounts {
        layer := &Layer{[]*Node{}, incomingLayer, nil}
        if incomingLayer != nil {
            incomingLayer.Outgoing = layer
        }

        // Populate nodes
        for nodeIndex := range nodeCount {
            fmt.Printf("Creating Node (%d, %d)\n", layerIndex, nodeIndex)
            bias := &Bias{rand.NormFloat64() * 0.2, 0}
            incoming := []*Weight{}
            node := &Node{bias, layer, transfers[layerIndex], incoming, []*Weight{}, 0, 0, 0}
            if incomingLayer != nil {
                // Populate incoming weights
                for _, incomingNode := range incomingLayer.Nodes {
                    weight := &Weight{rand.NormFloat64() * 0.2, incomingNode, node, 0}
                    incomingNode.OutgoingWeights = append(incomingNode.OutgoingWeights, weight)
                    node.IncomingWeights = append(node.IncomingWeights, weight)
                    model.Weights = append(model.Weights, weight)
                    fmt.Printf("Added weight: %f\n", weight.Weight)
                }
            }
            layer.Nodes = append(layer.Nodes, node)
            model.Nodes = append(model.Nodes, node)
        }
        model.Layers = append(model.Layers, layer)
        incomingLayer = layer
    }
    return model
}