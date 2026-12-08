# CFD × Scrambling — estudo estacionário com Reynolds variável

Este projeto foi reconstruído **a partir dos códigos originais de Black–Scholes**
(`bse_paper-main-13.zip`), conservando a arquitetura e a organização que já
funcionavam: `run.py`, `method/`, `equation/`, `optimize/`, `utils/`, `configs/`.

## Pergunta científica

**Como o scrambling do circuito quântico se relaciona com o treinamento de uma
HQPINN de Navier–Stokes estacionária, e como isso muda quando o circuito é Frozen
ou Trainable?** O objetivo é **medir correlações**, não pressupor vantagem
quântica nem afirmar causalidade.

### Modelo físico

Para um cilindro fixo em um canal 2D:

- Entrada única parametrizada: `(x, y, Re)`;
- Saída: `(u, v, p)`; pressão **cinemática** (`p/rho`) do OpenFOAM;
- `nu(Re) = U_mean * D / Re`;
- equações estacionárias: `u ux + v uy + px - nu (uxx+uyy)=0`,
  `u vx + v vy + py - nu (vxx+vyy)=0`, `ux+vy=0`;
- entrada parabólica, paredes e cilindro no-slip, saída pressão nula e
  gradiente x de velocidade nulo;
- referência: `Re=[10,20,30,40]` para PDE, validação em `15,25,35`,
  teste em `12,22,32,38`. Estes Reynolds não recebem *rótulos CFD* durante
  treino, embora a rede seja parametrizada em Re.

**Nota física:** `training.data.count_per_re=0` significa physics-only. A PDE
usa somente os Reynolds de `cfd_train` por padrão, não `Re` uniformemente no
intervalo. O CFD existente é usado na avaliação e **precisa ser validado
fisicamente**; convergência numérica do OpenFOAM não basta.

### Arquitetura — proveniência

Quatro módulos do ZIP original foram **copiados literalmente**, sem reescrever
seu circuito:

- `method/torch_qnn.py`: `AngleEmbedding(RX(pi*tanh(x)))` +
  `StronglyEntanglingLayers(Rot(phi,theta,omega), CNOT)` + medições locais Z;
- `method/hnn.py`: `HybridCQN` e controle `freeze_quantum`;
- `method/nn.py`: `MLP` e ativações;
- `utils/device.py`: backend PyTorch CPU/CUDA/MPS e teste MPS de autograd.

O modelo CFD utiliza **a mesma composição BSE**:

`(x,y,Re) -> MLP (hidden, blocks, saída n_qubits) -> RX(pi*tanh) -> Rot/CNOT (V camadas) -> <Z0>...<Z_(n-1)> -> Linear(n_qubits,3) -> (u,v,p)`.

Na configuração `range_pattern: original`, usamos exatamente a sequência
CNOT de StronglyEntanglingLayers do BSE (8 CNOTs por camada com 8 qubits).
Para o estudo de scrambling o DEFAULT tem os cinco padrões do projeto CFD
anterior: **brick, chain, lambda, hyperbolic, supercube**. Cada padrão usa
**7 CNOTs por camada** com 8 qubits; mantivemos RX, Rot e os readouts Z
originais BSE. A sequência de arestas por camada está em `method/entanglement.py`.

**CUIDADO CIENTÍFICO:** estas são *adaptações da conectividade* do projeto SU(4)
anterior para CNOT, não os mesmos circuitos SU(4). O Supercube usa a ordem
provisória do estudo anterior (7*(L-1) conexões cúbicas + 7 hiperbólicas),
ainda sem auditoria exata contra Wu et al. O grupo `original` é referência BSE,
mas tem 8 CNOTs por camada, portanto não integra o controle de gates pareados.

O projeto usa **state-vector PyTorch**, não equipamento quântico real.

### Scrambling — definição rigorosa

Mede `Size(V† Z_j V)` diretamente com os pesos da camada Rot/CNOT. O resultado
é a média do peso de Pauli de cada operador, calculado por traço parcial:

`Size(O) = sum_k [1 - ||Tr_k(O)||_F² / (2·2^n)]`, com `O=V† Z_j V`.

O padrão é a média sobre `Z_0,...,Z_(n-1)`; também é possível usar somente
`q0`. **Não** usamos a aproximação Haar SU(4) do projeto CFD antigo. A entrada
`RX` não altera o tamanho total por ser uma rotação local aplicada antes de V;
esta propriedade depende de `data_reuploading: false`, obrigatória neste estudo.

Recomendamos comparar `scrambling_initial` com a loss e os erros de validação,
e `scrambling_final - scrambling_initial` com o ganho Trainable–Frozen nas
mesmas seeds. Correlação não identifica causalidade: o padrão CNOT pode alterar
expressividade e otimização por outras vias.

## Instalação (Mac, Linux, CUDA)

```bash
cd ~/Research
unzip ~/Downloads/cfd_scrambling_bse_5topologias.zip
cd cfd_scrambling_bse_5topologias
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Para GPU NVIDIA, instale a distribuição **CUDA** do PyTorch apropriada ao
servidor; `pip install torch` sozinho pode instalar um build sem CUDA.

**CPU (float32 ou float64)**:

```bash
python run_backend_check.py --device cpu --dtype float32 --pattern brick
python run.py --method HSWAP --mode frozen --device cpu --smoke --output results/smoke_cpu_frozen
```

**Apple MPS (float32/complex64; validação obrigatória)**:

```bash
python run_backend_check.py --device mps --dtype float32 --pattern brick
python run.py --method HSWAP --mode trainable --device mps --dtype float32 --smoke --output results/smoke_mps
```

**CUDA (float32/complex64 ou float64/complex128)**:

```bash
python run_backend_check.py --device cuda --dtype float32 --pattern brick
python run.py --method HSWAP --mode trainable --device cuda --dtype float32 --smoke --output results/smoke_cuda
```

O `run_backend_check.py` executa o circuito **real** com autograd e
Navier–Stokes, testando derivadas de segunda ordem. O projeto **não promete**
que MPS ou CUDA funcionarão em todo hardware: se um backend solicitado não
estiver disponível, haverá erro em vez de CPU silenciosa. MPS não admite
`float64` nem `complex128`.

## Dados CFD existentes — sem repetir OpenFOAM

Se já existem `~/Research/hybrid_cfd/data/cfd/re*.npz` (campos `x`, `y`, `vol`
produzidos no trabalho anterior), copie-os:

```bash
cp ~/Research/hybrid_cfd/data/cfd/re*.npz data/cfd/
```

**Não recrie casos OpenFOAM desnecessariamente.** Caso seja necessário gerar
novos casos, o projeto inclui `run_cfd.py`, `cfd/` e `run_export.py` derivados
do código CFD anterior (Gmsh+OpenFOAM). Eles não foram executados neste ambiente
sem OpenFOAM. `run_export.py` requer campos `C` e `V` no último instante do
caso; caso ausentes, use `postProcess -func writeCellCentres` e
`postProcess -func writeCellVolumes` no ambiente OpenFOAM.

## Experimentos

Há **um único `configs/common.yaml`** com PDE/BC/amostragem/scheduler e um
único `configs/experiment.yaml` com a arquitetura e grade. Não criamos N YAMLs
nem reescrevemos o treinador por rodada.

```bash
# Dois passos para verificar toda a infraestrutura
python run.py --smoke --method HSWAP --pattern brick --mode frozen --device cpu --output results/smoke_brick_frozen
python run.py --smoke --method HSWAP --pattern brick --mode trainable --device cpu --output results/smoke_brick_trainable

# Conferir a grade sem rodar
python run_sweep.py --study hybrid --dry-run
python run_sweep.py --study classical --dry-run

# Rodar os experimentos (3 seeds, Frozen/Trainable, V=3/4 por padrão)
python run_sweep.py --study hybrid --device cpu --dtype float32

# Ablação clássica de widths 32/64/128 × 3/4/5 hidden layers × 3 seeds
python run_sweep.py --study classical --device cpu --dtype float32
```

Para uma **triagem barata**, altere apenas as listas `controls` no YAML,
por exemplo `range_patterns: [brick, hyperbolic]`, `layers: [3]`,
`seeds: [42]`, e use `--steps 100`. Coloque triagens em `--output-root
results/pilot` para não misturá-las às rodadas definitivas.

O cosine annealing já está no treinamento: `1e-3 -> 1e-5` durante 10000
passos, com `scheduler.step()` após `optimizer.step()`. A taxa é salva em
`history.csv`.

Cada run gera `config_used.json`, `initial.pt`, `final.pt`,
`history.csv`, `metrics.json` e, nas híbridas, `scrambling_history.csv`;
checkpoints do otimizador são intermediários. O conjunto de **teste** só é
avaliado após a seleção final:

```bash
python run_evaluate.py --run results/study/hybrid/hybrid_brick_v3_frozen_s42 --split test
```
A inicialização é pareada: Frozen e Trainable usam a mesma seed, o mesmo
peso inicial do circuito e os mesmos pontos da PDE.

## Análise

```bash
python run_analysis.py --root results/study --out results/analysis
```

Produz `runs.csv`, `correlations.csv`, `paired_frozen_trainable.csv` e gráficos
PDF: scrambling × loss (painéis Frozen/Trainable e profundidades), curvas
médias das três seeds e boxplots CFD. Correlações são calculadas **após média
por seed em cada padrão**, para não inflar o tamanho amostral. Use o notebook
`IC_CFD_SCRAMBLING_analise.ipynb` para explorar os mesmos resultados.

Compare erros de validação; preserve os Reynolds de teste para análise final.
A pressão é alinhada por um offset de gauge em cada Re para calcular o erro
físico, com a referência CFD **centralizada** no denominador; o erro não
alinhado também é registrado.

## Escopo e limites

- Experimentos CPU passaram localmente. **CUDA e MPS não foram testados neste ambiente**.
- Nenhum CFD é distribuído como verdade física nesta entrega; use e valide
  os dados locais.
- O cálculo de scrambling mede a camada **variacional** Rot/CNOT exata, não
  uma capacidade Haar média.
- As **cinco conectividades** do experimento anterior estão implementadas,
  mas usando CNOT em lugar de SU(4). Os operator sizes SU(4) e CNOT **não são
  numericamente equivalentes**, portanto não devem ser misturados em gráficos
  de correlação ou usados como se fossem os mesmos circuitos.
- As sequências modificadas de CNOT são intervenções estruturais, não provas
  de que scrambling cause uma melhoria. Entre os controles futuros:
  inicializações específicas, métricas físicas, seeds adicionais e rede
  clássica pareada em parâmetros e tempo de execução.
