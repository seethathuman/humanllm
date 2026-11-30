package model

// dataset.go: parse datasets

import (
    "encoding/json"
    "os"
)

type TrainingSample struct {
    Input []float64
    Output []float64
}

type Dataset = []TrainingSample

func NewDataset(path string) (Dataset, error){
    content, err := os.ReadFile(path)
    if err != nil {
        return Dataset{}, err
    }
    dataset := Dataset{}
    err = json.Unmarshal(content, &dataset)
    return dataset, err
}