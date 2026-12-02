package model

import (
	"encoding/binary"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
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

func (model *Model) SaveModel(path string) error {
    fmt.Printf("saving to %s\n", path)

    data := make([]byte, 8 + len(model.Nodes) + len(model.Weights))
    binary.BigEndian.AppendUint32(data, uint32(len(model.Nodes)))
    binary.BigEndian.AppendUint32(data, uint32(len(model.Weights)))

    for _, node := range model.Nodes {
        bits := math.Float64bits(node.Bias.Bias)
        binary.BigEndian.AppendUint64(data, bits)
    }

    for _, weights := range model.Weights {
        bits := math.Float64bits(weights.Weight)
        binary.BigEndian.AppendUint64(data, bits)
    }
    err := os.WriteFile(path, data, 0777) // ooh... dangerous!!
    fmt.Printf("finishesd writing buffers (%dB), err=%v\n",len(data),  err)
    return err
}

func (model *Model) LoadModel(path string) error {
    data, err := os.ReadFile(path)
    if err != nil {
        log.Println(err)
        return err
    }

    nodeCount := binary.BigEndian.Uint32(data[0:4])
    weightCount := binary.BigEndian.Uint32(data[4:8])

    if int(nodeCount) != len(model.Nodes) || int(weightCount) != len(model.Weights) {
        log.Printf("could not load: model does not fit: (%d : %d) : (%d : %d)",
            int(nodeCount),
            len(model.Nodes),
            int(weightCount),
            len(model.Weights))
        return os.ErrInvalid // tbd: better error
    }

    weightsOffset := 8
    for index, node := range model.Nodes {
        bits := binary.BigEndian.Uint64(data[8 + index * 8:8 + index * 8 + 8])
        node.Bias.Bias = math.Float64frombits(bits)
        weightsOffset += 8
    }

    for index, weight := range model.Weights {
        bits := binary.BigEndian.Uint64(data[weightsOffset + index * 8:weightsOffset + index * 8 + 8])
        weight.Weight = math.Float64frombits(bits)
    }
    fmt.Println("loaded model correctly!!!!!!!!11!")
    return nil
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