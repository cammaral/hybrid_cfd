"""Exact operator size of the actual Rot/CNOT variational unitary (n<=8).

O_j=V^dagger Z_j V expanded in Pauli strings. Operator size is the squared
Pauli-coefficient-weighted Hamming weight; computed without enumerating 4^n
Paulis, via partial traces. No Haar or SU(4) approximation is involved.
Only the variational V is included; input RX is local at the circuit start,
and local conjugation leaves total Pauli weight invariant for no-reupload.
"""
from __future__ import annotations
import torch
from method.torch_qnn import _apply_single_qubit_gate, _rot, _cnot_inverse_permutation


@torch.no_grad()
def unitary_from_layer(layer):
    """Columns of U are evolved basis states, evaluated in CPU complex128."""
    n=layer.n_qubits
    if n>8:
        raise ValueError('Exact scrambling limited to 8 qubits by default')
    dim=2**n
    state=torch.eye(dim,dtype=torch.complex128)
    with torch.no_grad():
        # Keep the MPS copy at its supported source dtype. A combined device /
        # float64 conversion can dispatch a Double cast through Metal.
        weights=layer.weights.detach().cpu().to(dtype=torch.float64)
        edges_by_layer=getattr(layer, 'entanglement_edges', None)
        if edges_by_layer is None:
            edges_by_layer=[[(c,(c+dist)%n) for c in range(n)] if n>1 else []
                            for dist in layer.ranges]
        for ell,edges in enumerate(edges_by_layer):
            for wire in range(n):
                phi,theta,omega=weights[ell,wire].unbind(0)
                gate=_rot(phi,theta,omega,torch.complex128)
                state=_apply_single_qubit_gate(state,gate,wire,n)
            for control,target in edges:
                inverse=_cnot_inverse_permutation(n,control,target,torch.device('cpu'))
                state=state.index_select(1,inverse)
    return state.T.contiguous()


@torch.no_grad()
def operator_size_from_unitary(U,readout=0):
    U=U.detach().cpu().to(dtype=torch.complex128)
    n=int(round(torch.log2(torch.tensor(U.shape[0])).item()))
    dim=2**n
    if U.shape!=(dim,dim) or not 0<=readout<n:
        raise ValueError('Expected 2**n square unitary, valid readout')
    # Z at readout (wire0 is most significant bit).
    basis=torch.arange(dim)
    z=1-2*((basis>>(n-1-readout))&1)
    O=U.conj().T @ (z.to(U.dtype)[:,None]*U)
    # p_j(nonidentity) = 1 - ||Tr_j(O)||_F^2 / (2*2^n).
    shape=[2]*(2*n)
    sizes=[]
    for j in range(n):
        red=O.reshape(shape).diagonal(dim1=j,dim2=n+j).sum(dim=-1)
        prob=1-red.abs().square().sum().real/(2*dim)
        sizes.append(float(prob.clamp(0,1)))
    return float(sum(sizes))


@torch.no_grad()
def measure(layer,readout='all'):
    U=unitary_from_layer(layer)
    n=layer.n_qubits
    indices=range(n) if readout=='all' else (int(str(readout).removeprefix('q')),)
    values={f'q{i}':operator_size_from_unitary(U,i) for i in indices}
    return {'operator_size':float(sum(values.values())/len(values)),
            'readouts':values,
            'n_qubits':n, 'topology':getattr(layer,'entanglement_topology','original'),
            'entanglement_edges':getattr(layer,'entanglement_edges',None),
            'cnot_count':sum(len(e) for e in getattr(layer,'entanglement_edges',[])),
            'ranges':list(layer.ranges) if getattr(layer,'entanglement_topology','original')=='original' else None,
            'definition':'Pauli-weight operator size of V† Z_q V, exact statevector (not Haar)'}
