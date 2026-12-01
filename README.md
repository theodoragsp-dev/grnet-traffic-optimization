# GRNET Traffic Optimization

An optimization study exploring how the number of available routing paths affects network congestion in the GRNET network.

## Overview

This project investigates how many alternative paths are required per traffic demand to achieve optimal network load distribution.

Two Linear Programming formulations are studied:

- Link-Path formulation
- Node-Link formulation

The objective is to minimize maximum link utilization across the network.

## Dataset

The experiment uses the GRNET network topology from the REPETITA dataset.

- 37 nodes
- 84 directed links
- 1,332 traffic demands

## Technologies

- Python
- NetworkX
- PuLP
- CBC Solver
- Matplotlib
- Linear Programming

## Key Finding

Allowing two candidate paths per traffic demand achieves the same optimal maximum link utilization as the Node-Link formulation in the studied GRNET instance.

## Project Status

Course: Network Design and Management

Department: Electrical and Computer Engineering

Institution: University of the Peloponnese

Academic Year: 2026–2027
