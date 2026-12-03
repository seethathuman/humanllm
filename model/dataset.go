package model

// dataset.go: parse datasets

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"math/rand"
	"os"
	"strings"
)

type TrainingSample struct {
	Input  []float64
	Output []float64
}

type Dataset struct {
	Samples []TrainingSample
	Format  string
}

var DatasetFormatError error = errors.New("Invalid dataset format")

func ParseIDX(labelData []byte, imageData []byte) (Dataset, error) {
	dataset := Dataset{}
	/* label format (msb first):
	     0 magic=4
	     4 itemCount=4
	   8+n label=1
	*/

	labelCount := binary.BigEndian.Uint32(labelData[4:8])
	dataset.Samples = make([]TrainingSample, labelCount)
	for index := range labelCount {
		sample := TrainingSample{}
		sample.Output = make([]float64, 10)
		sample.Output[labelData[8+index]] = 1.0
		dataset.Samples[index] = sample
	}

	/* image format (msb first):
	      0 magic=4
	      4 itemCount=4
	      8 rows=4
	     12 columns=4
	   16+n pixel=1
	*/
	imageCount := binary.BigEndian.Uint32(imageData[4:8])
	rows := binary.BigEndian.Uint32(imageData[8:12])
	columns := binary.BigEndian.Uint32(imageData[12:16])

	if imageCount != labelCount {
		return Dataset{}, DatasetFormatError
	}

	for index := range imageCount {
		sample := &dataset.Samples[index]
		for pixel := range rows * columns {
			sample.Input = append(sample.Input, float64(imageData[16+index*(rows*columns)+pixel])/255)
		}
	}
	dataset.Format = "idx"
	return dataset, nil
}

func NewDataset(path string) (Dataset, error) {
	parts := strings.Split(strings.ToLower(path), ".")
	switch parts[len(parts)-1] {
	case "json":
		content, err := os.ReadFile(path)
		if err != nil {
			return Dataset{}, err
		}

		dataset := Dataset{}
		dataset.Format = "json"
		err = json.Unmarshal(content, &dataset.Samples)
		return dataset, err
	case "idx":
		labelData, err := os.ReadFile(path + ".labels")
		if err != nil {
			return Dataset{}, err
		}
		imageData, err := os.ReadFile(path + ".images")
		if err != nil {
			return Dataset{}, err
		}
		return ParseIDX(labelData, imageData)
	}
	return Dataset{}, DatasetFormatError
}

func (dataset Dataset) InjectNoise() Dataset {
    var injectedSet Dataset

    injectedSet.Samples = make([]TrainingSample, len(dataset.Samples))

	for index, sample := range dataset.Samples {
	     injectedInputs := make([]float64, len(sample.Input))
	    injectedOutputs := make([]float64, len(sample.Output))
	    copy(injectedInputs, sample.Input)
	    copy(injectedOutputs, sample.Output)
        injectedSample := TrainingSample{injectedInputs, injectedOutputs}
	    for inputIndex, input := range sample.Input {
	        injectedSample.Input[inputIndex] = min(max((input + rand.NormFloat64() / 20), 0), 1)
	    }
		injectedSet.Samples[index] = injectedSample
	}
    injectedSet.Format = dataset.Format
    return injectedSet
}

func (dataset Dataset) Subset(count int) Dataset {
	var subset Dataset
	if count < 0 || count >= len(dataset.Samples) {
		return dataset
	}
	subset.Samples = make([]TrainingSample, count)
	for index := range count {
		subset.Samples[index] = dataset.Samples[rand.Intn(len(dataset.Samples))]
	}
	subset.Format = dataset.Format
	return subset
}
