package main

import (
	"fmt"
	"image"
	"log"
	"math"
	"time"

	"github.com/ebitengine/debugui"
	"github.com/hajimehoshi/ebiten/v2"
	"github.com/hajimehoshi/ebiten/v2/ebitenutil"
	_ "github.com/hajimehoshi/ebiten/v2/ebitenutil"
	"github.com/hajimehoshi/ebiten/v2/inpututil"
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
    rateL float64

    visualize int
    coLorp bool
    nodeSize int
    resolution int
    fpsThrottle int
    datasetPath string

    transfers []*model.TransferFunction
    transferIdx []int

    debugUIEnabled bool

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
        game.loadedModel.Train(game.loadedDataset.Subset(100), game.rate)

        game.iteration++
        if game.iteration % 500 == 0 {
            game.lossHistory = append(game.lossHistory, float32(game.loadedModel.DatasetLoss(game.loadedDataset)))
        }
        if len(game.lossHistory) > 50000 {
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
                image.Rect(450, 0, 900, 100),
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
                image.Rect(900, 0, 1100, 300),
                func(layout debugui.ContainerLayout) {
                    context.Text(fmt.Sprintf("Learn Rate=%.5f", game.rate))
                    context.SliderF(&game.rateL, -5, 0, 1e-10, 0).On(func() {
                        game.rate = math.Pow(10, game.rateL)
                    })
                    var text string
                    if !game.isTraining {
                        context.Text("Layers")
                        layers := context.Slider(&game.layerCount, 2, 6, 1)
                        layers.On(func() {
                            for len(game.layers) < game.layerCount {game.layers = append(game.layers, 2)}
                            for len(game.layers) > game.layerCount {game.layers = game.layers[:len(game.layers)-1]}
                        })
                        context.Loop(len(game.layers), func(i int) {
                            context.Dropdown(&game.transferIdx[i], transferNames).On(func() {
                                game.transfers[i] = transfers[game.transferIdx[i]]
                            })
                            context.NumberField(&game.layers[i], 1)
                        })
                        create := context.Button("Create Model")
                        create.On(func() {
                            game.loadedModel = model.NewModel(game.layers, game.transfers)
                        })
                        text = "Start Training!!!"
                    } else {
                        context.Text(fmt.Sprintf(
                            "training...\nit.%d\n%.2f/s\n%.0fs",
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
                image.Rect(900, 300, 1100, 600),
                func(layout debugui.ContainerLayout) {
                    context.Dropdown(&game.visualize, visualizationNames)
                    context.TextField(&game.datasetPath).On(func() {
                        var err error
                        game.loadedDataset, err = model.NewDataset(game.datasetPath)
                        if err != nil {
                            log.Printf("could not load dataset: %v", err)
                            game.datasetPath += " (invalid)"
                        }
                        fmt.Printf("loaded dataset %s\n", game.datasetPath)
                    })
                    context.Text("Network")
                    context.Text("Scale factor")
                    context.Slider(&game.nodeSize, 1, 20, 1)

                    context.Text("2D")
                    context.Checkbox(&game.coLorp, "Blend colors")
                    context.Text("Resolution⁻¹")
                    context.Slider(&game.resolution, 1, 16, 1)

                    context.Text("General")
                    context.Text("FPS throttle⁻¹")
                    context.Slider(&game.fpsThrottle, 1, 30, 1)
                })
        	context.Window(
        	    "Brain",
        	    image.Rect(1100, 0, 1200, 600),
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
    if inpututil.IsKeyJustPressed(ebiten.KeySpace) {
        game.debugUIEnabled = !game.debugUIEnabled
    }
    return nil
}

func (game *Game) Draw(screen *ebiten.Image) {
    game.tick++
    if game.tick % game.fpsThrottle == 0 {
        visualizations[game.visualize](game.loadedModel, game.loadedDataset, screen, game)
    }
    if game.debugUIEnabled {
        game.debugui.Draw(screen)
        ebitenutil.DebugPrintAt(screen, "Space: Toggle UI", 0, 0)
    }
}

func (game *Game) Layout(outsideWidth, outsideHeight int) (screenWidth, screenHeight int) {
    return 1200, 600
}

func main() {
    var err error

    game := &Game{}

    game.visualize = 0
    game.coLorp = false
    game.fpsThrottle = 2
    game.resolution = 8

    game.rateL = -4
    game.rate = math.Pow(10, game.rateL)

    game.layers = []int{2,2,2}
    game.transferIdx = []int{2,2,1}

    game.transfers = []*model.TransferFunction{model.NewSiLU(), model.NewSiLU(), model.NewSigmoid()}
    game.layerCount = len(game.layers)

    game.debugUIEnabled = true

    game.datasetPath = "dataset_berry.json"
    game.loadedModel = model.NewModel(game.layers, game.transfers)
    game.loadedDataset, err = model.NewDataset(game.datasetPath)
    if err != nil {
        log.Fatalf("could not load dataset: %v", err)
    }

    ebiten.SetWindowSize(1200, 600)
    ebiten.SetWindowTitle("humanml gui")
    ebiten.SetScreenClearedEveryFrame(false)

    if err := ebiten.RunGame(game); err != nil {
        log.Fatal(err)
    }
}