package main

import (
	"image/color"
	"math"
	"slices"

	"github.com/hajimehoshi/ebiten/v2"
	"github.com/hajimehoshi/ebiten/v2/vector"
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
        
        vector.StrokeLine(screen, lastX + ox, lastY + oy, x + ox, y + oy, 2, strokeColor, true)
        lastX = x
        lastY = y
    }
}