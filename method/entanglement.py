"""Variational CNOT connectivity for BSE Torch Rot/CNOT circuits.

The ORIGINAL PennyLane StronglyEntanglingLayers is an untouched reference.
For the five scrambling topologies, the 7 ordered two-qubit connections per
unit follow the provisional 8-wire patterns from the prior CFD prototype.
Each edge denotes CNOT(control,target), *not* an SU(4) gate. Thus the
connectivity is comparable, but the circuit/scrambling metrics are not
numerically interchangeable with earlier Haar-SU(4) measurements.
"""
from __future__ import annotations
import torch
from .torch_qnn import _cnot_inverse_permutation

N_QUBITS = 8
TOPOLOGIES = {
    'brick': [(0,1),(2,3),(4,5),(6,7),(1,2),(3,4),(5,6)],
    'chain': [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7)],
    'lambda': [(0,1),(6,7),(1,2),(5,6),(2,3),(4,5),(3,4)],
    'hyperbolic': [(0,1),(2,3),(4,5),(6,7),(0,2),(4,6),(0,4)],
    'supercube': [(0,1),(2,3),(4,5),(6,7),
                  (0,2),(1,3),(4,6),(5,7),
                  (0,4),(1,5),(2,6),(3,7)],
}
PATTERNS = ('original', *TOPOLOGIES)


def layer_edges(pattern: str, n_qubits: int, n_layers: int):
    """One ordered list of CNOT edges for each variational Rot layer.

    The five 8-wire structures have 7 CNOTs per unit. Supercube has the
    provisional 7*(V-1) cube-edges followed by 7 hyperbolic edges, matching
    the *earlier CFD code convention*, not an audited paper's precise gates.
    The 'original' has the native BSE 8 CNOTs per layer and is a separate
    reference; it must not be treated as a gate-count-matched sixth topology.
    """
    if n_layers < 1:
        raise ValueError('n_layers must be positive')
    if pattern == 'original':
        return [[(control,(control+((ell % (n_qubits-1))+1))%n_qubits)
                 for control in range(n_qubits)]
                for ell in range(n_layers)] if n_qubits>1 else [[] for _ in range(n_layers)]
    if pattern not in TOPOLOGIES:
        raise ValueError(f'Unknown topology: {pattern}. Choose {PATTERNS}')
    if n_qubits != N_QUBITS:
        raise ValueError('The five scrambling topologies require exactly 8 qubits')
    if pattern != 'supercube':
        return [list(TOPOLOGIES[pattern]) for _ in range(n_layers)]
    cube = TOPOLOGIES['supercube']
    n = 7*(n_layers-1)
    pre = (cube*((n+len(cube)-1)//len(cube)))[:n]
    seq = pre + TOPOLOGIES['hyperbolic']
    return [seq[7*i:7*(i+1)] for i in range(n_layers)]


def configure_topology(qnn, pattern: str):
    """Retain original Rot/RX/measurements and replace CNOT permutations only."""
    layer=qnn.q_layer
    edge_by_layer=layer_edges(pattern,layer.n_qubits,layer.n_layers)
    layer.entanglement_edges=edge_by_layer
    layer.entanglement_topology=pattern
    if pattern=='original':
        return edge_by_layer  # Original BSE untouched
    # Forward uses the cache names in _cnot_names, so replace only those lists.
    names_by_layer=[]
    for ell,edges in enumerate(edge_by_layer):
        names=[]
        for j,(control,target) in enumerate(edges):
            key=f'_topology_cnot_inverse_{ell}_{j}'
            layer.register_buffer(key,
                _cnot_inverse_permutation(layer.n_qubits,control,target,
                                          torch.device('cpu')),persistent=False)
            names.append(key)
        names_by_layer.append(names)
    layer._cnot_names=names_by_layer
    return edge_by_layer
