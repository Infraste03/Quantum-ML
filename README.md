# Quantum Machine Learning: Reinforcement Learning in Quantum Environments

## Overview

This repository contains an implementation of a university project developed in March 2024 that explores integrating quantum computing techniques into reinforcement learning algorithms.

The project investigates different extensions of classical reinforcement learning approaches within quantum environments, with particular attention to exploration-exploitation strategies, multi-agent reinforcement learning, and partially observable scenarios.

The implementation builds upon the MDPQuantum framework developed by Cuellar et al. (2023), extending its original functionality through additional experimental approaches.

## Repository Structure

The repository is organized into three main directories:

| Directory | Description |
|---|---|
| `eGreedyandDQL/` | Experiments involving epsilon-greedy exploration strategies and Q-learning extensions. |
| `MultiAgente/` | Extensions of reinforcement learning to multi-agent environments. |
| `parzialmente_osserv_QQL/` | Experiments involving partially observable environments and Grover-based action selection. |

The repository also includes the university project report and the final presentation:

- [Project Report](Relazione_Progetto_HPC.pdf)
- [Project Presentation](Presentazione_quantum_finale.pptx)

## Project Contributions

The project explores several extensions to the original MDPQuantum implementation, including:

- Alternative exploration-exploitation strategies.
- Extensions to multi-agent reinforcement learning scenarios.
- Experiments involving partially observable environments.
- Integration of a Grover-based quantum circuit using Qiskit.
- Quantum measurement-based action selection.
- Introduction of additional exploration parameters.
- Collection and monitoring of rewards during training.

These contributions were developed for educational and experimental purposes as part of a university project.

In particular, the `QuantumQLearning` function extends the original `QLearning` implementation by incorporating a Grover-based quantum circuit into the action selection procedure.

## Technologies

The project primarily relies on:

- Python
- NumPy
- Qiskit
- Matplotlib
- Quantum circuit simulation
- Reinforcement learning algorithms

## Original Work and Acknowledgements

This project builds upon the following research work:

> M. P. Cuellar, M. C. Pegalajar, L. G. B. Ruiz,
> G. Navarro, C. Cano, and L. Servadei.
> "Implementation of Markov Decision Processes into quantum
> algorithms for reinforcement learning."
> 1st Workshop on Quantum Artificial Intelligence, 2023.

Original repository:
[MDPQuantum](https://github.com/manupc/MDPQuantum)

Upstream reference version:
[June 29, 2023](https://github.com/manupc/MDPQuantum/tree/82e206a0b003d838939952d9b39a8d576e47fbaa)

The original authors are acknowledged for providing the foundational implementation upon which this university project was developed.

A detailed description of the provenance of the reviewed reinforcement learning code, including the distinction between inherited components and project-specific contributions, is available in [NOTICE.md](NOTICE.md).

## License

Original contributions for which Francesca Stefano holds the necessary copyright and licensing rights are made available under the MIT License.

Third-party code, including components inherited from MDPQuantum, is not relicensed under the MIT License.
All applicable upstream rights and attribution requirements remain unaffected.

For further information, please refer to:

- [MIT License](LICENSE)
- [License Scope](LICENSE-CONTRIBUTIONS.md)
- [Attribution and Code Provenance](NOTICE.md)

## Academic and Experimental Disclaimer

This repository was developed as part of a university project for educational and experimental purposes.

The implementation represents exploratory work and is not intended to be a production-ready reinforcement learning framework. No claims are made regarding the scientific validation, optimality, or quantum advantage of the
implemented approaches.

## Author

**Francesca Stefano**

University project — March 2024

GitHub: [Infraste03](https://github.com/Infraste03)
