// (c) 2026, gemini

// this file was written by ai
// i truly could not be bothered to write image processing code

package model

import (
	"math"
	"math/rand/v2"
)

type AugmentConfig struct {
	MaxRotationDeg float64 // e.g., 15.0 for ±15 degrees
	MaxShear       float64 // e.g., 0.2 for ±0.2 shear factor
	MaxTranslatePx float64 // e.g., 2.0 for ±2.0 pixels shift
	MinScale       float64 // e.g., 0.85 for 85% scale (0 defaults to 1.0)
	MaxScale       float64 // e.g., 1.15 for 115% scale (0 defaults to 1.0)
	NoiseStdDev    float64 // e.g., 0.05 for subtle pixel noise
}

var DefaultAugment = AugmentConfig{
	MaxRotationDeg: 15,
	MaxShear:       0.2,
	MaxTranslatePx: 5.0,
	MinScale:       0.6,
	MaxScale:       1.5,
	NoiseStdDev:    0.035,
}

// Augment returns a new Dataset where every sample has random rotation,
// scaling, shearing, translation, and Gaussian noise applied.
func Augment(src Dataset, rows, cols int, cfg AugmentConfig) Dataset {
	if src.Format != "idx" {
		return src
	}
	dst := make([]TrainingSample, len(src.Samples))
	maxRad := cfg.MaxRotationDeg * math.Pi / 180.0

	minScale := cfg.MinScale
	maxScale := cfg.MaxScale
	if minScale <= 0 {
		minScale = 1.0
	}
	if maxScale <= 0 {
		maxScale = 1.0
	}

	for i, sample := range src.Samples {
		// Copy Output/Label slice so the new dataset doesn't share underlying memory
		outCopy := make([]float64, len(sample.Output))
		copy(outCopy, sample.Output)

		// Pick random parameters for this specific sample
		angle := (rand.Float64()*2 - 1) * maxRad
		scale := minScale + rand.Float64()*(maxScale-minScale)
		shearX := (rand.Float64()*2 - 1) * cfg.MaxShear
		shearY := (rand.Float64()*2 - 1) * cfg.MaxShear
		tx := (rand.Float64()*2 - 1) * cfg.MaxTranslatePx
		ty := (rand.Float64()*2 - 1) * cfg.MaxTranslatePx

		transformed := transformImage(sample.Input, rows, cols, angle, scale, shearX, shearY, tx, ty)
		noisy := addGaussianNoise(transformed, cfg.NoiseStdDev)

		dst[i] = TrainingSample{
			Input:  noisy,
			Output: outCopy,
		}
	}
	return Dataset{
		Samples: dst,
		Format:  src.Format,
	}
}

func transformImage(img []float64, rows, cols int, angle, scale, shearX, shearY, tx, ty float64) []float64 {
	out := make([]float64, rows*cols)

	cx := float64(cols-1) / 2.0
	cy := float64(rows-1) / 2.0

	cosA := math.Cos(angle)
	sinA := math.Sin(angle)

	// Forward affine linear part M = Scale * Rotation * Shear:
	// [ a  b ]         [ cosA  -sinA ] [   1     shearX ]
	// [ c  d ] = scale [ sinA   cosA ] [ shearY    1    ]
	a := scale * (cosA - sinA*shearY)
	b := scale * (cosA*shearX - sinA)
	c := scale * (sinA + cosA*shearY)
	d := scale * (sinA*shearX + cosA)

	det := a*d - b*c
	if math.Abs(det) < 1e-9 {
		copy(out, img)
		return out
	}

	// Invert the 2x2 matrix to map destination pixels back to source coordinates
	invDet := 1.0 / det
	invA := d * invDet
	invB := -b * invDet
	invC := -c * invDet
	invD := a * invDet

	for y := range rows {
		// Subtract translation (ty) before applying the inverse rotation/scale/shear
		dy := float64(y) - cy - ty
		for x := range cols {
			// Subtract translation (tx) before applying the inverse rotation/scale/shear
			dx := float64(x) - cx - tx

			srcX := invA*dx + invB*dy + cx
			srcY := invC*dx + invD*dy + cy

			out[y*cols+x] = bilinearSample(img, rows, cols, srcX, srcY)
		}
	}

	return out
}

func bilinearSample(img []float64, rows, cols int, x, y float64) float64 {
	// Return background value (0.0) if outside image bounds
	if x < 0 || x > float64(cols-1) || y < 0 || y > float64(rows-1) {
		return 0.0
	}

	x0 := int(math.Floor(x))
	y0 := int(math.Floor(y))
	x1 := min(x0+1, cols-1)
	y1 := min(y0+1, rows-1)

	wx := x - float64(x0)
	wy := y - float64(y0)

	top := img[y0*cols+x0]*(1-wx) + img[y0*cols+x1]*wx
	bottom := img[y1*cols+x0]*(1-wx) + img[y1*cols+x1]*wx

	return top*(1-wy) + bottom*wy
}

func addGaussianNoise(img []float64, stdDev float64) []float64 {
	if stdDev <= 0 {
		return img
	}

	for i, val := range img {
		noisy := val + rand.NormFloat64()*stdDev
		// Clamp pixel intensities back to [0.0, 1.0]
		img[i] = max(0.0, min(1.0, noisy))
	}
	return img
}