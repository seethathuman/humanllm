package main

import (
	"fmt"
	"image"
	"image/color"
	"log"
	"time"

	"github.com/ebitengine/debugui"
	"github.com/hajimehoshi/ebiten/v2"
	_ "github.com/hajimehoshi/ebiten/v2/ebitenutil"
	"github.com/hajimehoshi/ebiten/v2/vector"
	"github.com/seethathuman/humanllm/model"
)

type Game struct {
    debugui debugui.DebugUI
    layerCount int
    layers []int
    isTraining bool
    trainTime time.Time
    iteration int
    rate float64
    coLorp bool
    visualize func(*model.Model, model.Dataset, *ebiten.Image, *Game)
    loadedDataset model.Dataset
    loadedModel *model.Model
    lossHistory []float32
}

func (game *Game) ToggleTraining() {
    game.isTraining = !game.isTraining
    game.trainTime = time.Now()
    game.iteration = 0
    for game.isTraining {
        game.loadedModel.Train(game.loadedDataset.Subset(-1), game.rate)

        game.iteration++
        if game.iteration % 60 == 0 {
            game.lossHistory = append(game.lossHistory, float32(game.loadedModel.DatasetLoss(game.loadedDataset)))
        }
        if len(game.lossHistory) > 3600 {
            game.lossHistory = game.lossHistory[1:]
        }
    }
}

func (game *Game) UpdateConfig() (debugui.InputCapturingState, error) {
    return game.debugui.Update(
        func(context *debugui.Context) error {
            // update callback, build windows
            context.Window(
                "Report Card",
                image.Rect(150, 0, 500, 100),
                func(layout debugui.ContainerLayout) {
                    context.DrawOnlyWidget(func(screen *ebiten.Image) {
                        lineGraph(game.lossHistory, screen)
                    })
                    context.Text(fmt.Sprintf(
                        "Loss ≈ %.4f",
                        game.loadedModel.DatasetLoss(game.loadedDataset)))
                })
            context.Window(
                "Gym",
                image.Rect(0, 0, 150, 250),
                func(layout debugui.ContainerLayout) {
                    context.Text("Layers")
                    layers := context.Slider(&game.layerCount, 2, 6, 1)
                    layers.On(func() {
                        for len(game.layers) < game.layerCount {game.layers = append(game.layers, 2)}
                        for len(game.layers) > game.layerCount {game.layers = game.layers[:len(game.layers)-1]}
                    })
                    context.Loop(len(game.layers), func(i int) {
                        context.NumberField(&game.layers[i], 1)
                    })
                    create := context.Button("Create Model")
                    create.On(func() {
                        game.loadedModel = model.NewModel(game.layers, model.NewLeakyRelu())
                    })

                    context.Text("Learn Rate")
                    context.SliderF(&game.rate, 1e-5, 1e-2, 1e-5, 5)
                    var text string
                    if !game.isTraining {
                        text = "Start Training!!!"
                    } else {
                        context.Text(fmt.Sprintf(
                            "currently training... \n(it. %d, %.2f/s) %.0fs",
                            game.iteration,
                            float64(game.iteration) / time.Now().Sub(game.trainTime).Seconds(),
                            time.Now().Sub(game.trainTime).Seconds()))
                        text = "STOP (˶°ㅁ°) !!"
                    }
                    button := context.Button(text)
                    button.On(func() { go game.ToggleTraining() })
                })
        	context.Window(
        	    "Brain",
        	    image.Rect(600, 0, 800, 450),
        	    func (layout debugui.ContainerLayout) {
                    context.Text("Weights")
                    context.Loop(len(game.loadedModel.Weights), func(i int) {
                        weight := game.loadedModel.Weights[i]
                        context.SliderF(&weight.Weight, -10, 10, 1e-100, 3)
                    })
                    context.Text("Bias")
                    context.Loop(len(game.loadedModel.Nodes), func(i int) {
                        node := game.loadedModel.Nodes[i]
                        context.SliderF(&node.Bias.Bias, -10, 10, 1e-100, 3)
                    })
        	    })
        	return nil
        });
}

func (game *Game) Update() error {
    _, err := game.UpdateConfig()
    if err != nil {
    	return err
    }
    return nil
}


func visualize2D(model *model.Model, dataset model.Dataset, screen *ebiten.Image, game *Game) {
    goodColor := color.RGBA{21,101,192,255}
    badColor := color.RGBA{195, 58, 54, 255}

    game.layers[0] = 2
    game.layers[len(game.layers)-1] = 2

    const resolution = 4
    for x := range 800 / resolution {
        for y := range 450 / resolution {
            outputs := model.Compute([]float64{float64(x) / (800 / resolution), float64(y) / (450 / resolution)})
            a, b := outputs[0], outputs[1]
            col := coLorp(goodColor, badColor, a / (a + b))
            vector.FillRect(
                screen,
                float32(x * resolution),
                float32(y * resolution),
                resolution,
                resolution,
                col,
                false)
        }
    }
    for _, sample := range dataset {
        x, y := float32(sample.Input[0] * 800), float32(sample.Input[1] * 450)
        a, b := sample.Output[0], sample.Output[1]

        var col color.Color

        if game.coLorp {
            col = coLorp(goodColor, badColor, a / (a + b))
        } else {
            if a > b {
                col = goodColor
            } else {
                col = badColor
            }
        }

        output := model.Compute(sample.Input)

        vector.FillCircle(screen, x, y, 7, col, false)
        if ((output[0] > output[1] && sample.Output[0] > sample.Output[1]) ||
            (output[0] < output[1] && sample.Output[0] < sample.Output[1])){
            vector.StrokeCircle(screen, x, y, 7, 1.5, goodColor, false)
        } else {
            vector.StrokeCircle(screen, x, y, 7, 1.5, badColor, false)
        }
    }
}

func (game *Game) Draw(screen *ebiten.Image) {
    if game.visualize != nil {
        game.visualize(game.loadedModel, game.loadedDataset, screen, game)
    } else {

    }
    game.debugui.Draw(screen)
}

func (game *Game) Layout(outsideWidth, outsideHeight int) (screenWidth, screenHeight int) {
    return 800, 450
}

func main() {
    var err error

    if err != nil {
        log.Fatalf("could not load dataset: %v", err)
    }
    game := &Game{}

    game.visualize = visualize2D
    game.coLorp = false

    game.layers = []int{2,2,2}
    game.layerCount = len(game.layers)

    game.loadedModel = model.NewModel(game.layers, model.NewLeakyRelu())
    game.loadedDataset, err = model.NewDataset("dataset_berry.json")

    ebiten.SetWindowSize(800, 450)
    ebiten.SetWindowTitle("humanml gui")

    if err := ebiten.RunGame(game); err != nil {
        log.Fatal(err)
    }
}