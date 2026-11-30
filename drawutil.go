package main

import (
	"image/color"
	"math"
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