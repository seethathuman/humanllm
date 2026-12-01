package main

import (
	"fmt"
	"image"
	"log"
	"time"

	"github.com/ebitengine/debugui"
	"github.com/hajimehoshi/ebiten/v2"
	_ "github.com/hajimehoshi/ebiten/v2/ebitenutil"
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
    visualize int
    coLorp bool
    nodeSize int
    tick int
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
                image.Rect(500, 0, 650, 250),
                func(layout debugui.ContainerLayout) {
                    context.Text("Learn Rate")
                    context.SliderF(&game.rate, 1e-5, 1e-2, 1e-5, 5)
                    var text string
                    if !game.isTraining {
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
                "Visualize",
                image.Rect(500, 250, 650, 550),
                func(layout debugui.ContainerLayout) {
                    context.Dropdown(&game.visualize, visualizationNames)
                    context.Text("Network: Node Size")
                    context.Slider(&game.nodeSize, 5, 20, 1)
                    context.Checkbox(&game.coLorp, "2D: Blend colors")
                })
        	context.Window(
        	    "Brain",
        	    image.Rect(650, 0, 800, 450),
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

func (game *Game) Draw(screen *ebiten.Image) {
    game.tick++
    if game.tick % 2 == 0 {
        return // max 30 fps
    }

    visualizations[game.visualize](game.loadedModel, game.loadedDataset, screen, game)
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

    game.visualize = 0
    game.coLorp = false

    game.layers = []int{2,2,2}
    game.layerCount = len(game.layers)

    game.loadedModel = model.NewModel(game.layers, model.NewLeakyRelu())
    game.loadedDataset, err = model.NewDataset("dataset_berry.json")

    ebiten.SetWindowSize(800, 450)
    ebiten.SetWindowTitle("humanml gui")
    ebiten.SetScreenClearedEveryFrame(false)

    if err := ebiten.RunGame(game); err != nil {
        log.Fatal(err)
    }
}