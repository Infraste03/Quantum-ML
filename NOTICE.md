# Attribution and Code Provenance

## 1. Upstream source

This project builds upon the MDPQuantum implementation
developed by Cuellar et al.

Original repository:
https://github.com/manupc/MDPQuantum

Reference version (June 29, 2023):
https://github.com/manupc/MDPQuantum/tree/82e206a0b003d838939952d9b39a8d576e47fbaa

Original reference:

M.P. Cuellar, M.C. Pegalajar, L.G.B. Ruiz, G. Navarro,
C. Cano, L. Servadei,
"Implementation of Markov Decision Processes into quantum
algorithms for reinforcement learning",
1st Workshop on Quantum Artificial Intelligence, 2023.

The upstream README requests citation of this work.
No explicit software license was identified in the
referenced upstream version.

## 2. Code provenance

The following analysis refers to:

parzialmente_osserv_QQL/algorithms.py

Recorded version:
https://github.com/Infraste03/Quantum-ML/blob/4a1074088f75f5f81520d4bd854757d3f80a7133/parzialmente_osserv_QQL/algorithms.py

| Function | Provenance |
|---|---|
| runEnvironment | Inherited with minor modifications |
| ValueIteration | Inherited from MDPQuantum |
| ExtractPolicyFromVTable | Inherited from MDPQuantum |
| eGreedyPolicy | Inherited from MDPQuantum |
| AgentPolicy | Inherited from MDPQuantum |
| QuantumQLearning | Extension of the original QLearning function |

## 3. Project-specific contributions

The modifications introduced in QuantumQLearning include:

- Integration of a Grover-based quantum circuit using Qiskit.
- Modification of the exploration-exploitation action
  selection strategy using the quantum measurement outcome.
- Introduction of additional exploration parameters.
- Collection and return of rewards during training.

These modifications are documented in the following
commit by Francesca Stefano, dated March 2, 2024:

https://github.com/Infraste03/Quantum-ML/commit/2dffc6e72f8537b1392180dcc211880201543de1

The QuantumQLearning function also retains elements of the
original QLearning implementation. It should therefore
not be considered an entirely independent implementation.

## 4. Licensing and copyright

Original contributions for which Francesca Stefano holds
the necessary rights are made available under the MIT License.

Inherited third-party code is not relicensed by this project.
All applicable upstream rights and attribution notices
remain unaffected.

Permission to redistribute inherited code must be obtained
from the appropriate rights holders where required.

See LICENSE and LICENSE-CONTRIBUTIONS.md.

## 5. Scope of this notice

This notice documents the provenance of the specific file
reviewed above. It does not constitute a comprehensive
copyright audit of the entire repository or a validation
of the scientific correctness of the implementation.
