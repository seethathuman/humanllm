package main

import (
	"fmt"
	"image/color"
	"math"
	"slices"
	"sort"

	"github.com/hajimehoshi/ebiten/v2"
	"github.com/hajimehoshi/ebiten/v2/ebitenutil"
	"github.com/hajimehoshi/ebiten/v2/text/v2"
	"github.com/hajimehoshi/ebiten/v2/vector"
	"github.com/seethathuman/humanllm/model"
)

func lineGraph(data []float32, screen *ebiten.Image) {
    axisColor := color.RGBA{9, 17, 55, 255}
    bgColor := color.RGBA{2, 1, 36,255}
    strokeColor := color.RGBA{9, 82, 126, 255}

    height := screen.Bounds().Dy()
    width := screen.Bounds().Dx()

    screen.Fill(bgColor)
    
    if len(data) < 2 {
        return
    }
        
    ox := float32(screen.Bounds().Min.X)
    oy := float32(screen.Bounds().Min.Y)
    
    // x, y axis
    vector.StrokeLine(screen, ox, oy, ox, float32(height) + oy, 8, axisColor, true)
    vector.StrokeLine(screen, ox, oy + float32(height), float32(width) + ox,oy + float32(height),  8, axisColor, true)
    
    high := slices.Max(data) / 0.8
    
    lastX := float32(0)
    lastY := (1 - (data[0] / high)) * float32(height)
    
    for i, value := range data {
        x := (float32(i) / float32(len(data))) * float32(width)
        y := (1 - (value / high)) * float32(height)
        
        if i % 5 == 0 {
             vector.StrokeLine(screen, ox + x, oy, ox + x, float32(height) + oy, 1.5, axisColor, true)
        }
        vector.StrokeLine(screen, lastX + ox, lastY + oy, x + ox, y + oy, 2, strokeColor, false)
        lastX = x
        lastY = y
    }
}

type visualizer func(model *model.Model, dataset model.Dataset, screen *ebiten.Image, game *Game)
var visualizations []visualizer = []visualizer{visualizeNetwork, visualize2D, visualizeMNIST, visualizeNothing}
var visualizationNames []string = []string{"Network", "2D", "Drawing", "None"}

var transfers []*model.TransferFunction = []*model.TransferFunction{model.NewLeakyRelu(), model.NewSigmoid(), model.NewSiLU(), model.NewELU(), model.NewSoftMax()}
var transferNames []string = []string{"Leaky ReLU", "Sigmoid", "SiLU", "ELU", "Softmax"}

var lossNames []string = []string{"Squared Loss", "CCE Loss"}
var losses []*model.LossFunction = []*model.LossFunction{model.NewSquaredLoss(), model.NewCategoricalCrossEntropyLoss()}

func visualizeNetwork(model *model.Model, dataset model.Dataset, screen *ebiten.Image, game *Game) {
    // visualize neural network
    nodeColor := color.RGBA{80, 100, 148, 255}
    negNodeColor := color.RGBA{141, 83, 70, 255}
    weightColor := color.RGBA{153, 176, 228, 255}
    negWeightColor := color.RGBA{233, 180, 142, 255}
    bgColor := color.RGBA{236, 199, 251, 255}
    screen.Fill(bgColor)
    const padX = 100.0
    const padY = 100.0
    for layerIndex, layer := range model.Layers {
        for nodeIndex, node := range layer.Nodes {
            // for each layer: x = (((width - pad) / layers) * layerIdx) + (pad / 2)
            // for each node: y = (((height - pad) / nodes) * nodeIdx) + (pad / 2)
            x := (((1200.0 - padX) / float32(len(model.Layers))) * float32(layerIndex)) + (padX / 2.0)
            y := (((600.0 - padY) / float32(len(node.Layer.Nodes))) * float32(nodeIndex)) + (padY / 2.0) + float32(((600.0 - padY) / len(node.Layer.Nodes))) / 2.0

            for nodeIndex1, weight := range node.OutgoingWeights {
                x1 := (((1200.0 - padX) / float32(len(model.Layers))) * (float32(layerIndex) + 1.0)) + (padX / 2.0)
                y1 := (((600.0 - padY) / float32(len(weight.OutgoingNode.Layer.Nodes))) * float32(nodeIndex1)) + (padY / 2.0) + (((600.0 - padY) / float32(len(weight.OutgoingNode.Layer.Nodes)))) / 2.0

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
                float32(game.nodeSize) * float32(math.Abs(node.Bias.Bias) * 5.0),
                col,
                true)
            ebitenutil.DebugPrintAt(screen, fmt.Sprintf("%.2f", node.Bias.Bias), int(x), int(y))
        }
    }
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
    for _, sample := range dataset.Samples {
        x, y := float32(sample.Input[0] * 1200), float32(sample.Input[1] * 600)
        a, b := sample.Output[0], sample.Output[1]

        var col color.Color

        if a > b {
            col = goodColor
        } else {
           col = badColor
        }

        output := model.Compute(sample.Input)

        if len(output) < 2 {
            return
        }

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
    // do lots of nothing
    vector.FillRect(screen, 0, 0, 1200, 600, color.RGBA{0,0,0,64}, false)
}

func visualizeMNIST(model *model.Model, dataset model.Dataset, screen *ebiten.Image, game *Game) {
    game.layers[0] = 784
    game.layers[len(game.layers)-1] = 10

    screen.Fill(color.RGBA{9, 31, 71, 255})

    mX, mY := ebiten.CursorPositionF()
    x := (mX - 50) * (28.0 / 500)
    y := (mY - 50) * (28.0 / 500)
    if ebiten.IsMouseButtonPressed(ebiten.MouseButtonLeft) && (0 < x && x < 28 && 0 < y && y < 28){
        if math.IsNaN(game.lX) || math.IsNaN(game.lY) {
            game.lX, game.lY = x, y
        }
        vector.StrokeLine(
            game.canvas,
            float32(x),
            float32(y),
            float32(game.lX),
            float32(game.lY),
            1,
            color.White,
            true)
        game.lX, game.lY = x, y
    } else {
        game.lX = math.NaN()
        game.lY = math.NaN()
    }

    op := ebiten.DrawImageOptions{}
    op.GeoM.Scale(500 / 28, 500 / 28)
    op.GeoM.Translate(50, 50)
    screen.DrawImage(game.canvas, &op)

    debugDisplayChoices(game.canvas, model, screen, 10, game.fontFace)
}

func debugDisplayChoices(image *ebiten.Image, model *model.Model, screen *ebiten.Image, choices int, font text.Face) {
        data := make([]byte, 28 * 28 * 4)
        image.ReadPixels(data)
        sample := image2sample(data)

        results := model.Compute(sample.Input)

        if len(results) < choices {
            return
        }

        indexes := []int{}
        for index := range choices {
            indexes = append(indexes, index)
        }

        sort.Slice(indexes, func(i, j int) bool {
            return results[indexes[i]] < results[indexes[j]]
        })
        
        slices.Reverse(indexes)
        
        for idx, index := range indexes {
            scale := 0.3 + results[index] * 0.8
            op := &text.DrawOptions{}
            op.GeoM.Scale(scale, scale)
            op.GeoM.Translate(550, float64((500 / choices) * idx + 50))
            text.Draw(screen, fmt.Sprintf(
                "%d : %.2f%%",
                index,
                results[index] * 100), font, op)
        }
}
func image2sample(data []byte) model.TrainingSample {
    var sample model.TrainingSample
    for i := 0; i < len(data) / 4; i++ {
        sample.Input = append(sample.Input, float64(data[i * 4]) / 255)
    }
    return sample
}