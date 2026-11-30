package main

import (
	"fmt"
	"image"
	"image/color"
	"log"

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
    iteration int
    loadedDataset model.Dataset
    loadedModel *model.Model
    lossHistory []float32
}

func (game *Game) ToggleTraining() {
    game.isTraining = !game.isTraining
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
                        game.loadedModel.DatasetLoss(game.loadedDataset, -1)))
                })
            context.Window(
                "Gym",
                image.Rect(0, 0, 150, 250),
                func(layout debugui.ContainerLayout) {
                    context.Text("Layers")
                    context.Slider(&game.layerCount, 2, 6, 1)
                    context.Loop(len(game.layers), func(i int) {
                        context.NumberField(&game.layers[i], 1)
                    })

                    var text string
                    if !game.isTraining {
                        text = "Start Training!!!"
                    } else {
                        context.Text(fmt.Sprintf(
                            "currently training... \n(it. %d, %.2f/s)", game.iteration, ebiten.ActualTPS()))
                        text = "STOP (˶°ㅁ°) !!"
                    }
                    button := context.Button(text)
                    button.On(game.ToggleTraining)
                })
        	context.Window(
        	    "Brain",
        	    image.Rect(600, 0, 800, 450),
        	    func (layout debugui.ContainerLayout) {
                    context.Text("Weights")
                    context.Loop(len(game.loadedModel.Weights), func(i int) {
                        weight := game.loadedModel.Weights[i]
                        context.SliderF(&weight.Weight, -1, 1, 1e-100, 3)
                    })
                    context.Text("Bias")
                    context.Loop(len(game.loadedModel.Nodes), func(i int) {
                        node := game.loadedModel.Nodes[i]
                        context.SliderF(&node.Bias.Bias, -1, 1, 1e-100, 3)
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
    if game.isTraining {
        game.iteration++
        game.loadedModel.Train()

        if game.iteration % 30 == 0 {
            game.lossHistory = append(game.lossHistory, float32(game.loadedModel.DatasetLoss(game.loadedDataset, -1)))
        }
        if len(game.lossHistory) > 36000 {
            game.lossHistory = game.lossHistory[1:]
        }
    }
    return nil
}


func visualize2D(model model.Model, dataset model.Dataset, screen *ebiten.Image) {
    goodColor := color.RGBA{21,101,192,128}
    badColor := color.RGBA{195, 58, 54, 128}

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
        col := coLorp(goodColor, badColor, a / (a + b))
        vector.StrokeCircle(screen, x, y, 7, 1.5, color.White, false)
        vector.FillCircle(screen, x, y, 7, col, false)
    }
}

func (game *Game) Draw(screen *ebiten.Image) {
    visualize2D(*game.loadedModel, game.loadedDataset, screen)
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