package model

// dataset.go: parse datasets

import (
	"encoding/json"
	"math/rand"
	"os"
)

type TrainingSample struct {
    Input []float64
    Output []float64
}

type Dataset []TrainingSample

func NewDataset(path string) (Dataset, error) {
    content, err := os.ReadFile(path)
    if err != nil {
        return Dataset{}, err
    }
    dataset := Dataset{}
    err = json.Unmarshal(content, &dataset)
    return dataset, err
}

func (dataset Dataset) Subset(count int) Dataset{
    var subset Dataset
    var disableRandom bool
    if count < 0 || count >= len(dataset) {
        count = len(dataset)
        disableRandom = true
    }
    for index := range count {
        var sample TrainingSample
        if disableRandom {
            sample = dataset[index]
        } else {
            sample = dataset[rand.Intn(len(dataset))]
        }
        subset = append(subset, sample)
    }
    return subset
}