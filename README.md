# districtingGA

`districtingGA` is a small collection of problem-specific genetic operators for multi-objective districting problems.

The operators are implemented as standalone `pymoo`-style components, so crossover, mutation, repair, sampling, and configuration modules can be inspected and reused independently.

This repository is based on the working paper draft:

`Problem-Specific Genetic Representation and Operators for Multi-objective Districting Problems`

Here, "working paper" means the current unpublished manuscript version that this codebase is based on. The code and naming may still change before formal publication.

Built-in configurations:

- `edge_overlap`
- `node_overlap`
- `node_swap`
- `tree_cut`

Main folders:

- `operators/`
- `configurations/`
- `problems/`
- `examples/`

For a public example, see:

- [examples/redistricting_USA.ipynb](./examples/redistricting_USA.ipynb)
- [examples/README.md](./examples/README.md)

The public example uses official U.S. Census downloads rather than bundled data files.
