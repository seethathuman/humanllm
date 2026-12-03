# humanllm

Machine learning in go, written from scratch

## What is this?

### Architecture

- Simple feedforward neural network
- Training is gradient descent with backpropogation

### Features

- Noise injection in input layer during training
- Per-layer activation funcions (model/activation.go)
  - Leaky ReLU
  - SiLU
  - Sigmoid
  - ELU

### Does not have:

- Sparse layers
- Normalization
- Momentum
- CNN support
- Memory
- Threading
- Performance

## GUI

The GUI is written with [Ebitegine](https://github.com/hajimehoshi/ebiten).

It currently supports these visualization modes (drawutil.go): 
- Network (FNN diagram)
- 2D (simple classification)
- Drawing (for MNIST models)

## Installation

[This project requires Go.](https://go.dev/doc/install)

To install:

```shell
go install -v github.com/seethathuman/humanllm@latest
```

### Usage

To start the GUI:

```shell
humanllm
```

## Benchmarks

mnist: 100 mini-batch, [100, 100], ELU+sigmoid: ~3.7 Iterations/s 

## why is it so slow and terrible???

humanllm: human's lousy learning machine