package main

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"log"
	"math"
	"time"

	"github.com/ebitengine/debugui"
	"github.com/hajimehoshi/ebiten/v2"
	"github.com/hajimehoshi/ebiten/v2/ebitenutil"
	"github.com/hajimehoshi/ebiten/v2/examples/resources/fonts"
	"github.com/hajimehoshi/ebiten/v2/inpututil"
	"github.com/hajimehoshi/ebiten/v2/text/v2"
	"github.com/seethathuman/humanllm/model"
)

type Game struct {
    debugui debugui.DebugUI
    debugUIEnabled bool

    visualize int
    nodeSize int
    coLorp bool
    resolution int
    canvas *ebiten.Image
    lX float64
    lY float64
    wrongSampleText string
    fpsThrottle int

    fontSource *text.GoTextFaceSource
    fontFace *text.GoTextFace

    isTraining bool
    trainTime time.Time
    iteration int
    rate float64
    rateL float64

    tick int
    lossHistory []float32

    mnistRandom bool
    batchSize int

    layerCount int
    layers []int
    transfers []*model.TransferFunction
    transferIdx []int

    lossesIdx int
    
    modelPath string
    datasetPath string
    loadedDataset model.Dataset
    loadedModel *model.Model
}

func (game *Game)   ToggleTraining() {
    game.isTraining = !game.isTraining
    game.trainTime = time.Now()
    game.iteration = 0

    for game.isTraining {
        batch := game.loadedDataset.Subset(game.batchSize).InjectNoise()
        if game.mnistRandom {
            batch = model.Augment(batch, 28, 28, model.DefaultAugment)
        }
        game.loadedModel.Train(batch, game.rate)

        game.iteration++
        if game.iteration % max(1, len(game.loadedDataset.Samples) / game.batchSize / 5) == 0 {
            loss := game.loadedModel.DatasetLoss(game.loadedDataset.Subset(500))
            game.rateL -= 0.002 // learning rate decay
            if game.rateL < -5 {
                game.rateL = -5
            }
            if math.IsNaN(float64(loss)) || math.IsInf(loss, 0) {
                game.isTraining = false
                log.Println("stopping training: invalid loss!!!")
            } else {
                game.lossHistory = append(game.lossHistory, float32(loss))
            }
        }
        if len(game.lossHistory) > 5000 {
            game.lossHistory = game.lossHistory[1:]
        }
    }
}

func (game *Game) UpdateConfig() (debugui.InputCapturingState, error) {
    game.rate = math.Pow(10, game.rateL)
    return game.debugui.Update(
        func(context *debugui.Context) error {
            // update callback, build windows
            context.Window(
                "Report Card",
                image.Rect(450, 0, 900, 100),
                func(layout debugui.ContainerLayout) {
                    if len(game.lossHistory) > 0 {
                        context.DrawOnlyWidget(func(screen *ebiten.Image) {
                            lineGraph(game.lossHistory, screen)
                        })
                        context.Text(fmt.Sprintf(
                            "Loss ≈ %.4f",
                            game.lossHistory[len(game.lossHistory)-1]))
                    }
                })
            context.Window(
                "Gym",
                image.Rect(900, 0, 1100, 300),
                func(layout debugui.ContainerLayout) {
                    context.Header("Train", true, func() {
                        context.Text(fmt.Sprintf("Learn Rate=%.5f", game.rate))
                        context.SliderF(&game.rateL, -5, 0, 1e-10, 0)
                        context.Text("Batch size")
                        context.Slider(&game.batchSize, 100, 1000, 1)
                        context.Checkbox(&game.mnistRandom, "Transform images")
                        var text string
                        if !game.isTraining {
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
                    context.Header("Model", true, func() {
                        context.Dropdown(&game.lossesIdx, lossNames).On(func() {
                            // if loss is CCE, use softmax
                            if game.lossesIdx == 1 {
                                game.transferIdx[len(game.layers)-1] = 4
                            }
                        })
                        context.Text("Layers")
                        layers := context.Slider(&game.layerCount, 2, 6, 1)
                        layers.On(func() {
                            // add a layer
                            for len(game.layers) < game.layerCount {
                                game.layers = append(game.layers, 2)
                                game.transferIdx = append(game.transferIdx, 0)}
                            // remove a layer
                            for len(game.layers) > game.layerCount {
                                game.layers = game.layers[:len(game.layers)-1]
                                game.transferIdx = game.transferIdx[:len(game.transferIdx)-1]}
                        })
                        context.Loop(len(game.layers), func(i int) {
                            context.Dropdown(&game.transferIdx[i], transferNames)
                            context.NumberField(&game.layers[i], 1)
                        })
                        context.Button("Create Model").On(func() {
                            game.transfers = make([]*model.TransferFunction, 0)
                            for _, transfer := range game.transferIdx {
                                game.transfers = append(game.transfers, transfers[transfer])
                            }
                            game.loadedModel = model.NewModel(game.layers, game.transfers, *losses[game.lossesIdx])
                        })
                    })
                })
            context.Window(
                "Visualize",
                image.Rect(900, 300, 1100, 600),
                func(layout debugui.ContainerLayout) {
                    context.TextField(&game.datasetPath).On(func() {
                        var err error
                        game.loadedDataset, err = model.NewDataset(game.datasetPath)
                        if err != nil {
                            log.Printf("could not load dataset: %v", err)
                            game.datasetPath += " (invalid)"
                        }
                        fmt.Printf("loaded dataset %s\n", game.datasetPath)
                    })
                    context.Dropdown(&game.visualize, visualizationNames)
                    context.Text("--Network--")
                    context.Text("Scale factor")
                    context.Slider(&game.nodeSize, 1, 20, 1)

                    context.Text("--2D--")
                    context.Checkbox(&game.coLorp, "Blend colors")
                    context.Text("Resolution⁻¹")
                    context.Slider(&game.resolution, 1, 16, 1)

                    context.Text("--Drawing--")
                    context.Button(game.wrongSampleText).On(func() {
                        if game.loadedDataset.Format != "idx" {
                            game.wrongSampleText = "Not an image dataset"
                            return
                        }
                        var wrongSamples []*model.TrainingSample
                        for _, sample := range game.loadedDataset.Samples {
                            results := game.loadedModel.Compute(sample.Input)
                            if len(results) != 10 {
                                // not an image model
                                game.wrongSampleText = "Not an image model"
                                return
                            }
                            if maxIndex(results) != maxIndex(sample.Output) {
                                wrongSamples = append(wrongSamples, &sample)
                            }
                        }
                        if len(wrongSamples) <= 0 {
                            game.wrongSampleText = "100%"
                            return
                        }
                        game.wrongSampleText = fmt.Sprintf(
                            "%.2f%% (%d/%d)",
                            (float64(len(wrongSamples)) / float64(len(game.loadedDataset.Samples))) * 100,
                            len(wrongSamples),
                            len(game.loadedDataset.Samples))
                        sample := wrongSamples[0]
                        image := make([]byte, 784 * 4)
                        for index, value := range sample.Input {
                            image[index * 4 + 0] = byte(value * 255)
                            image[index * 4 + 1] = byte(value * 255)
                            image[index * 4 + 2] = byte(value * 255)
                            image[index * 4 + 3] = 255
                        }
                        game.canvas.WritePixels(image)
                    })
                    context.Text("--None--")
                    context.Slider(&game.tick, 0, math.MaxInt32, 1)

                    context.Text("==General==")
                    context.Text("FPS throttle⁻¹")
                    context.Slider(&game.fpsThrottle, 1, 30, 1)
                    context.TextField(&game.modelPath)
                    context.Button("Load").On(func() {
                        game.loadedModel.LoadModel(game.modelPath)
                    })
                    context.Button("Save").On(func() {
                        game.loadedModel.SaveModel(game.modelPath)
                    })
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
    if inpututil.IsKeyJustPressed(ebiten.KeyC) {
        game.canvas.Fill(color.Black)
    }
    if inpututil.IsKeyJustPressed(ebiten.KeyV) {
        data := make([]byte, 784 * 4)
        game.canvas.ReadPixels(data)
        sample := image2sample(data)
        dataset := model.Dataset{
            Samples: []model.TrainingSample{sample},
            Format: "idx",
        }
        dataset = model.Augment(dataset, 28, 28, model.DefaultAugment)
        sample = dataset.Samples[0]
        image := make([]byte, 784 * 4)
        for index, value := range sample.Input {
            image[index * 4 + 0] = byte(value * 255)
            image[index * 4 + 1] = byte(value * 255)
            image[index * 4 + 2] = byte(value * 255)
            image[index * 4 + 3] = 255
        }
        game.canvas.WritePixels(image)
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

    game.debugUIEnabled = true

    game.visualize = 0
    game.coLorp = false
    game.fpsThrottle = 1
    game.resolution = 8
    game.wrongSampleText = "Find bad example"

    game.canvas = ebiten.NewImage(28, 28)
    game.canvas.Fill(color.Black)

    game.fontSource, err = text.NewGoTextFaceSource(bytes.NewReader(fonts.MPlus1pRegular_ttf))
    if err != nil { panic("bad font") }

    game.fontFace = &text.GoTextFace{
        Source: game.fontSource,
        Size: 48,
    }

    game.mnistRandom = true

    game.lossHistory = make([]float32, 0)
    game.rateL = -4
    game.rate = math.Pow(10, game.rateL)

    game.layers = []int{2,2,2}
    game.transferIdx = []int{2,2,1}
    game.lossesIdx = 0
    
    game.transfers = []*model.TransferFunction{model.NewSiLU(), model.NewSiLU(), model.NewSigmoid()}
    game.layerCount = len(game.layers)

    game.datasetPath = "dataset-samples/mnist.train.idx"
    game.loadedModel = model.NewModel(game.layers, game.transfers, *losses[game.lossesIdx])
    game.loadedDataset, err = model.NewDataset(game.datasetPath)

    game.modelPath = "model.hlm"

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