package model

import (
    "math/rand"
)

type Bias struct {
    bias float64
}

type Weight struct {
    weight float64
    incomingNode *Node
    outgoingNode *Node
}

type Node struct {
    bias *Bias
    layer *Layer
    transfer *TransferFunction // transfer function for incoming weights
    incomingWeights []*Weight
    outgoingWeights []*Weight

    // runtime
    value float64
    delta float64
}

type Layer struct {
    nodes []*Node
    incoming *Layer
    outgoing *Layer
}

type Model struct {
    layers []*Layer
    nodes []*Node
    weights []*Weight
}

type TransferFunction struct {
    transfer func(float64) float64
    derivative func(float64) float64
}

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

func NewModel(nodeCounts []int, transfer *TransferFunction) *Model {
    layers := []*Layer{}
    model := &Model{}

    var incomingLayer *Layer
    for _, nodeCount := range nodeCounts {
        // Nodes in this layer
        nodes := []*Node{}

        // Current layer
        layer := &Layer{nodes, incomingLayer, nil}
        if incomingLayer != nil {
            incomingLayer.outgoing = layer
        }

        // Populate nodes
        for range nodeCount {
            bias := &Bias{rand.Float64()}
            incoming := []*Weight{}
            node := &Node{bias, layer, transfer, incoming, []*Weight{}, 0, 0}
            if incomingLayer != nil {
                // Populate incoming weights
                for _, incomingNode := range incomingLayer.nodes {
                    weight := &Weight{rand.Float64(), incomingNode, node}
                    incomingNode.outgoingWeights = append(incomingNode.outgoingWeights, weight)
                    node.incomingWeights = append(node.incomingWeights, weight)
                }
            }
            nodes = append(nodes, node)
        }

        layers = append(layers, layer)
        incomingLayer = layer
    }

    model.layers = layers
    return model
}