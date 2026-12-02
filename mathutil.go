package main

import (
	"image/color"
	"math"
)

func maxIndex(nums []float64) int {
	maxIdx := 0
	for index, value := range nums {
		if value > nums[maxIdx] {
			maxIdx = index
		}
	}
	return maxIdx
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