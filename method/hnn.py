import torch.nn as nn
import torch as tc
from utils.device import pick_torch_device


class HybridCQN(nn.Module):
    """
    x -> (classical_pre | identidade) -> Linear(F->n_qubits) -> QNN -> (CQO: Linear->out | CQC: Linear->post_in -> classical_post)
    """
    def __init__(self, classical_pre: nn.Module | None, qnn_block: nn.Module,
                 classical_post: nn.Module | None = None,
                 input_dim: int = 2, output_dim: int = 1, post_in_dim: int | None = None,
                 device: str = "auto", dtype: tc.dtype = tc.float32,
                 freeze_quantum: bool = False):
        super().__init__()
        self.pre = classical_pre          # pode ser None
        self.qnn = qnn_block
        self.post = classical_post
        self.n_qubits = qnn_block.n_qubits
        self.n_output = qnn_block.n_output
        self.input_dim = input_dim
        # Ablação "circuito congelado": os pesos do circuito quântico ficam
        # aleatórios e NÃO são treinados (apenas a parte clássica aprende). Testa
        # se o ganho vem de TREINAR o circuito ou de um random quantum feature map.
        self.freeze_quantum = bool(freeze_quantum)

        # ===== NOVO: device/dtype =====
        self._torch_device = pick_torch_device(device)
        self._dtype = dtype
        # ==============================

        # F: dimensão de features após classical_pre (ou input_dim se pre=None)
        F = self._infer_out_dim(self.pre, input_dim)

        # Adaptador até o QNN (sem ativação). Se a pré-rede clássica já entrega
        # uma feature por qubit (F == n_qubits), não inserimos uma projeção
        # redundante: cada qubit recebe diretamente sua própria saída clássica.
        # (Guardado por pre is not None para não alterar QNN/CQNN puros, onde
        # pre=None e F=input_dim precisa ser mapeado para n_qubits.)
        if self.pre is not None and F == self.n_qubits:
            self.to_qubits = nn.Identity()
        else:
            self.to_qubits = nn.Linear(F, self.n_qubits, bias=True)

        if self.post is None:  # C->Q->Output
            self.q_out = nn.Linear(self.n_output, output_dim, bias=True)
        else:                  # C->Q->C
            Dpost = post_in_dim or self._infer_first_linear_in(self.post) or input_dim

            # Se a saída da QNN já possui exatamente a dimensão esperada pela
            # rede clássica posterior, não adicionamos uma projeção q->q
            # redundante. Isso é importante no HSWAP: mudar a posição do bloco
            # quântico não deve inserir uma camada linear extra apenas em
            # topology='post' ou 'both'.
            if self.n_output == Dpost:
                self.decode_to_post = nn.Identity()
            else:
                self.decode_to_post = nn.Linear(self.n_output, Dpost, bias=True)

        # ===== NOVO: mover módulo inteiro p/ device/dtype =====
        self.to(self._torch_device, dtype=self._dtype)

        # Congela os pesos do circuito quântico (mantém aleatórios, sem treino).
        # A parte clássica (pre, to_qubits, q_out) continua treinável.
        if self.freeze_quantum:
            for parameter in self.qnn.parameters():
                parameter.requires_grad_(False)

    @tc.no_grad()
    def _infer_out_dim(self, module: nn.Module | None, in_dim: int) -> int:
        if module is None:
            return in_dim
        # Infer shape where the given submodule currently lives. The outer
        # FlowNet places every submodule on the final device afterwards.
        first = next(module.parameters(), None)
        dev = first.device if first is not None else self._torch_device
        kind = first.dtype if first is not None else self._dtype
        y = module(tc.zeros(1, in_dim, device=dev, dtype=kind))
        return y.view(1, -1).shape[-1]

    def _infer_first_linear_in(self, module: nn.Module):
        for m in module.modules():
            if isinstance(m, nn.Linear):
                return m.in_features
        return None

    def forward(self, x):

        h = x if self.pre is None else self.pre(x)   # (B, F)
        q_in = self.to_qubits(h)                     # (B, n_qubits)  -- sem ativação
        q_out = self.qnn(q_in)                       # (B, n_qubits)
        if self.post is None:                        # CQO
            return self.q_out(q_out)                 # linear, sem ativação
        r_in = self.decode_to_post(q_out)
        return self.post(r_in)                       # CQC
