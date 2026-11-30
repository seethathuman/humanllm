package main

import (
	_ "fmt"
	"image"
	"log"

	"github.com/ebitengine/debugui"
	"github.com/hajimehoshi/ebiten/v2"
	_ "github.com/hajimehoshi/ebiten/v2/ebitenutil"
	"github.com/seethathuman/humanllm/model"
	_ "github.com/seethathuman/humanllm/model"
)

var loadedModel *model.Model

type Game struct {
    debugui debugui.DebugUI
}

func StartTraining() {

}

func (game *Game) Update() error {
    _, err := game.debugui.Update(
        func(context *debugui.Context) error {
            // update callback, build windows
        	context.Window(
        	    "Configure",
        	    image.Rect(0, 0, 320, 240),
        	    func (layout debugui.ContainerLayout) {
                    // build widgets
                    context.Text("Some text")
                    button := context.Button("start")
                    button.On(StartTraining)
        	    })
        	return nil
        });
    if err != nil {
    	return err
    }
    return nil
}

func (game *Game) Draw(screen *ebiten.Image) {
    game.debugui.Draw(screen)
}

func (game *Game) Layout(outsideWidth, outsideHeight int) (screenWidth, screenHeight int) {
    return 800, 450
}

func main() {
    loadedModel = model.NewModel([]int{}, model.NewLeakyRelu())
    game := &Game{}

    ebiten.SetWindowSize(800, 450)
    ebiten.SetWindowTitle("humanllm visualization")

    if err := ebiten.RunGame(game); err != nil {
        log.Fatal(err)
    }
}