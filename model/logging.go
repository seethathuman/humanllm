package model

import "fmt"

func (model *Model) PrintWeights() {
    fmt.Printf("Weights: \n")
    for index, weight := range model.Weights {
        fmt.Printf("w%d=%.4f, ∇=%.4f,\n", index, weight.Weight, weight.Gradient)
    }
    fmt.Println()
}
func (model *Model) PrintBiases() {
    fmt.Printf("Biases: \n")
    for index, node := range model.Nodes {
        fmt.Printf("b%d=%.4f, ∇=%.4f,\n", index, node.Bias.Bias, node.Bias.Gradient)
    }
    fmt.Println()
}