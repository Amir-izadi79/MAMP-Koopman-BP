# MAMP: Multi-Agent Motion Planning with Koopman-Enhanced Belief Propagation

A Julia implementation of multi-agent motion planning using belief propagation enhanced with Koopman operator theory for improved convergence and performance.

## Features

- **Multi-agent trajectory optimization** with collision avoidance
- **Koopman operator learning** for dynamics prediction
- **Enhanced belief propagation** with momentum and adaptive damping
- **Multiple scenarios**: Circle swap, obstacle fields, narrow passages, dense swarms
- **Comprehensive visualization** and animation capabilities
- **Spectral analysis** of Koopman operators

## Installation

```julia
using Pkg
Pkg.add(["LinearAlgebra", "Random", "Plots", "Distributions", "Statistics", "Printf"])