package main

import (
	"fmt"
	"image/color"
	"math"
	"slices"

	"github.com/hajimehoshi/ebiten/v2"
	"github.com/hajimehoshi/ebiten/v2/ebitenutil"
	"github.com/hajimehoshi/ebiten/v2/vector"
	"github.com/seethathuman/humanllm/model"
)

func lerp8(a, b uint32, t float64) uint8 {
	val := float64(a)*(1-t) + float64(b)*t
	return uint8(uint32(math.Round(val)) >> 8)
}

func coLorp(a, b color.Color, t float64) color.Color {
    t = math.Min(math.Max(t, 0), 1) // clamp
    rA, gA, bA, aA := a.RGBA()
    rB, gB, bB, aB := b.RGBA()

    return color.RGBA{
        lerp8(rA, rB, t),
        lerp8(gA, gB, t),
        lerp8(bA, bB, t),
        lerp8(aA, aB, t),
        }
}

func lineGraph(data []float32, screen *ebiten.Image) {
    axisColor := color.RGBA{9, 17, 55, 255}
    bgColor := color.RGBA{2, 1, 36,255}
    strokeColor := color.RGBA{9, 82, 126, 255}

    height := screen.Bounds().Dy()
    width := screen.Bounds().Dx()

    ox := float32(screen.Bounds().Min.X)
    oy := float32(screen.Bounds().Min.Y)

    screen.Fill(bgColor)

    // x, y axis
    vector.StrokeLine(screen, ox, oy, ox, float32(height) + oy, 8, axisColor, true)
    vector.StrokeLine(screen, ox, oy, float32(width) + ox,oy,  8, axisColor, true)

    if len(data) < 2 {
        return
    }
    
    high := slices.Max(data) / 0.8
    
    var lastX float32
    var lastY float32
    for i, value := range data {
        x := (float32(i) / float32(len(data))) * float32(width)
        y := (1 - (value / high)) * float32(height)
        
        vector.StrokeLine(screen, lastX + ox, lastY + oy, x + ox, y + oy, 2, strokeColor, false)
        lastX = x
        lastY = y
    }
}

type visualizer func(model *model.Model, dataset model.Dataset, screen *ebiten.Image, game *Game)
var visualizations []visualizer = []visualizer{visualizeNetwork, visualize2D, visualizeNothing}
var visualizationNames []string = []string{"Network", "2D", "None"}

var transfers []*model.TransferFunction = []*model.TransferFunction{model.NewLeakyRelu(), model.NewSigmoid(), model.NewSiLU()}
var transferNames []string = []string{"Leaky ReLU", "Sigmoid", "SiLU"}

func visualizeNetwork(model *model.Model, dataset model.Dataset, screen *ebiten.Image, game *Game) {
    // visualize neural network
    nodeColor := color.RGBA{80, 100, 148, 255}
    negNodeColor := color.RGBA{141, 83, 70, 255}
    weightColor := color.RGBA{153, 176, 228, 255}
    negWeightColor := color.RGBA{233, 180, 142, 255}
    bgColor := color.RGBA{236, 199, 251, 255}
    screen.Fill(bgColor)
    const padX = 100
    const padY = 100
    for layerIndex, layer := range model.Layers {
        for nodeIndex, node := range layer.Nodes {
            // for each layer: x = (((width - pad) / layers) * layerIdx) + (pad / 2)
            // for each node: y = (((height - pad) / nodes) * nodeIdx) + (pad / 2)
            x := (((1200 - padX) / len(model.Layers)) * layerIndex) + (padX / 2)
            y := (((600 - padY) / len(node.Layer.Nodes)) * nodeIndex) + (padY / 2) + (((600 - padY) / len(node.Layer.Nodes))) / 2

            for nodeIndex1, weight := range node.OutgoingWeights {
                x1 := (((1200 - padX) / len(model.Layers)) * (layerIndex + 1)) + (padX / 2)
                y1 := (((600 - padY) / len(weight.OutgoingNode.Layer.Nodes)) * nodeIndex1) + (padY / 2) + (((600 - padY) / len(weight.OutgoingNode.Layer.Nodes))) / 2

                col := weightColor
                if weight.Weight < 0 {
                    col = negWeightColor
                }
                vector.StrokeLine(
                    screen,
                    float32(x),
                    float32(y),
                    float32(x1),
                    float32(y1),
                    float32(math.Abs(weight.Weight)) * float32(game.nodeSize) + 1,
                    col,
                    true)
            }
            col := nodeColor
            if node.Bias.Bias < 0 {
                col = negNodeColor
            }
            vector.FillCircle(
                screen,
                float32(x),
                float32(y),
                float32(game.nodeSize) * float32(math.Abs(node.Bias.Bias) * 5),
                col,
                true)
            ebitenutil.DebugPrintAt(screen, fmt.Sprintf("%.2f", node.Bias.Bias), x, y)
        }
    }
}

func softMax(inputs []float64) []float64 {
    sum := 0.0
    for _, input := range inputs {
        sum += math.Exp(input)
    }
    for index, input := range inputs {
        inputs[index] = math.Exp(input) / sum
    }
    return inputs
}

func visualize2D(model *model.Model, dataset model.Dataset, screen *ebiten.Image, game *Game) {
    // visualizer for networks with 2 input nodes and 2 output nodes
    goodColor := color.RGBA{21,101,192,255}
    badColor := color.RGBA{195, 58, 54, 255}

    game.layers[0] = 2
    game.layers[len(game.layers)-1] = 2

    resolution := game.resolution
    for x := range 1200 / resolution {
        for y := range 600 / resolution {
            outputs := softMax(model.Compute([]float64{float64(x * resolution) / 1200, float64(y * resolution) / 600}))
            a, b := outputs[0], outputs[1]
            var col color.Color
            if game.coLorp {
                col = coLorp(badColor, goodColor, a / (a + b))
            } else {
                if a > b {
                    col = goodColor
                } else {
                    col = badColor
                }
            }
            vector.FillRect(
                screen,
                float32(x * resolution),
                float32(y * resolution),
                float32(resolution),
                float32(resolution),
                col,
                false)
        }
    }
    for _, sample := range dataset {
        x, y := float32(sample.Input[0] * 1200), float32(sample.Input[1] * 600)
        a, b := sample.Output[0], sample.Output[1]

        var col color.Color

        if a > b {
            col = goodColor
        } else {
           col = badColor
        }

        output := model.Compute(sample.Input)

        vector.FillCircle(screen, x, y, 9, color.White, true)
        if (output[0] > output[1]){
            vector.FillCircle(screen, x, y, 8, goodColor, true)
        } else {
            vector.FillCircle(screen, x, y, 8, badColor, true)
        }
        vector.FillCircle(screen, x, y, 5, col, true)
    }
}

func visualizeNothing(model *model.Model, dataset model.Dataset, screen *ebiten.Image, game *Game) {

}