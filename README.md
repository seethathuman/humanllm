# humanllm

Machine learning in go, written from scratch

## What is this?

### Architecture

- Simple feedforward neural network
- Training is gradient descent with backpropogation

### Features

- Noise injection in input layer during training
- Per-layer activation functions (model/activation.go)
  - Leaky ReLU
  - SiLU
  - Sigmoid
  - ELU
- L2 normalization
- Learn rate decay
- Different loss functions

### Does not have:

- Sparse layers
- Momentum
- CNN support
- Memory
- Threading (kinda)
- Performance of any kind
- ~~AI written code~~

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

## Usage

To start the GUI:

```shell
humanllm
```

### Sample models

To load a model, first configure the correct parameters and create
a boilerplate model in the Gym tab, then load the model in the Visualize tab.

- mnist_ELU100,sigmoid.hlm
  - 784 input nodes, 100 nodes (ELU), 10 output nodes (sigmoid)
- mnist_ELU100,softmax.hlm
  - 784 input nodes, 100 nodes (ELU), 10 output nodes (softmax)
- mnist_SiLU100,softmax.hlm
  - 784 input nodes, 100 nodes (SiLU), 10 output nodes (softmax)
- mnist_200,50,SiLU,ELU,softmax.hlm
  - 784 input nodes, 200 nodes (SiLU), 50 nodes (ELU), 10 output nodes (softmax)

## Benchmarks

mnist: 100 mini-batch, [100, 100], ELU+sigmoid: ~3.7 Iterations/s 

## why is it so slow and terrible???

humanllm: seethat**human**'s **L**ousy **L**earning **M**achine