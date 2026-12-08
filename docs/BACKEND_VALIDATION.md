# Validação dos backends — 8 de dezembro de 2026

## Escopo e ambiente

Correções executadas no próprio `hybrid_cfd`, preservando as alterações existentes,
resultados, dados e histórico Git. Nenhuma versão de biblioteca foi alterada.
Ambiente observado: Python 3.14.3, PyTorch 2.15.0, Apple Silicon com MPS;
CUDA indisponível. Treinamento MPS em float32, CPU testada em float32 e float64.

O sandbox não expõe Metal (`is_available() == False`). A validação definitiva foi
executada fora do sandbox com acesso à GPU: **59 passed, 20 skipped**; todos os
20 skips foram por ausência de CUDA. CUDA está **não testada neste computador**.

## Causa-raiz e correções

Reprodução isolada em um tensor MPS float32:

```python
w.detach().to(device='cpu', dtype=torch.float64)  # RuntimeError: Undefined type Double
w.detach().cpu().to(dtype=torch.float64)         # funciona
```

A cópia combinada passa pelo caminho MPS de conversão para Double. Transferir
primeiro no dtype de origem e converter já na CPU evita esse caminho. Metal não
suporta float64/complex128, conforme a [documentação oficial do PyTorch](https://docs.pytorch.org/docs/stable/notes/mps.html#double-precision-types).
O diagnóstico passa a usar CPU complex128, sem mover a rede e sem autograd.
A definição `V† Z_q V`, os pesos de Pauli, RX/Rot/CNOT, observáveis e topologias
foram preservados. O caso de um único qubit também foi corrigido no caminho de
reconstrução sem topologia configurada: não há CNOT consigo mesmo.

A implementação real/imaginária existente foi mantida. Ela aplica
`(Gr Sr - Gi Si, Gr Si + Gi Sr)` e a parte real de `<psi|O|psi>`; os testes
confirmam sua equivalência com a representação complexa. O dtype do simulador
agora acompanha os pesos após `.float()`, `.double()` e `.to(...)`, em vez de
usar metadados obsoletos da construção. Entradas incompatíveis geram erro com
os dispositivos/dtypes envolvidos, sem conversão escondida no forward.

## Arquivos alterados nesta tarefa

| Arquivo | Alteração |
|---|---|
| `utils/scrambling.py` | Cópia CPU antes do cast, análise sem autograd, tratamento de um qubit. |
| `method/torch_qnn.py` | Dtype derivado dos pesos, validação de entradas, seletor central também nos wrappers quânticos. Matemática real/imaginária preservada. |
| `method/flow.py` | Comentário atualizado para refletir seleção explícita sem fallback. |
| `optimize/trainer.py` | Smoke mantém scrambling inicial/final e salva checkpoint; rejeita gradientes não finitos. |
| `classical/train.py` | Rejeita norma de gradiente não finita; carrega checkpoint na CPU para preservar o tensor RNG CPU durante retomada em GPU. |
| `run_backend_check.py` | Verifica forward, derivadas de primeira/segunda ordem, backward, Adam, pesos Frozen/Trainable, dispositivos e preservação de pesos/gradientes durante scrambling. |
| `tests/test_backend_validation.py` | Nova matriz CPU/MPS/CUDA, equivalência numérica, derivadas, operator size e arquivos dos treinamentos. |
| `tests/test_gpu_optional.py` | Corrige descrição antiga sobre execução dos testes MPS. |
| `scripts/validate_backends.py` | Reproduz suíte, quatro diagnósticos CPU/MPS e seis treinos, registrando comandos, logs e checkpoints em pasta nova. Detecta CUDA quando presente. |
| `README.md`, `docs/BACKEND_VALIDATION.md` | Instruções e resultados reproduzíveis. |

Inspecionados sem necessidade de alteração funcional: `utils/device.py`,
`method/nn.py`, `method/hnn.py`, `equation/navier_stokes.py`, `optimize/losses.py`,
`run_classical.py`, `run_classical_grid.py`, `configs/classical.yaml`.

O resíduo continua calculando duas equações de momento e continuidade, com
`nu = U_mean D / Re`, pressão cinemática e derivadas espaciais. A normalização
permanece no grafo. A loss usa entrada parabólica, no-slip nas paredes/cilindro,
pressão zero e derivadas de velocidade em x na saída. Os testes existentes
incluem solução analítica Poiseuille, amostragem fora do cilindro e retomada CPU.

## Testes automatizados

Comando efetivo: `.venv/bin/python -m pytest -q`, com acesso ao Metal.
Resultado definitivo salvo: **59 passed, 20 skipped in 3.19s**.

A nova matriz compara saídas, gradientes das entradas, Hessianas das entradas e
backward de uma função das segundas derivadas até os parâmetros quânticos.
Inclui reuploading ligado/desligado como verificação do simulador existente,
sem habilitá-lo no experimento controlado. Tolerâncias da matriz: `atol=rtol=3e-4`
para float32 e `1e-10` para float64; o teste específico preexistente em float64
usa tolerâncias entre `1e-12` e `1e-10`.

Operator size é comparado usando exatamente os mesmos pesos arredondados entre
backends e uma cópia CPU double, com teste de unitariedade a `1e-12`.
Também é comparado com expansão explícita em Paulis para dois qubits;
a reconstrução de U é comparada com o circuito para todos os seis padrões,
incluindo original, Brick, Chain, Lambda, Hyperbolic e Supercube.

## Diagnósticos de backend

Todos os comandos abaixo retornaram 0 e `PASS`:

```bash
.venv/bin/python run_backend_check.py --method MLP --device cpu
.venv/bin/python run_backend_check.py --method HSWAP --device cpu
.venv/bin/python run_backend_check.py --method MLP --device mps
.venv/bin/python run_backend_check.py --method HSWAP --device mps
```

| Diagnóstico | Loss antes do Adam | Operator size após Adam |
|---|---:|---:|
| MLP CPU float32 | 4.247421384206973e-05 | — |
| MLP MPS float32 | 4.247421748004854e-05 | — |
| HSWAP CPU float32 | 8.718622666492593e-06 | 3.5715036870739136 |
| HSWAP MPS float32 | 8.718624485481996e-06 | 3.571503687073914 |

HSWAP desse diagnóstico usa quatro qubits e duas camadas. O scrambling inicial
foi 3.5718558960702116 em ambos. A loss é medida antes do passo e o scrambling
final depois dele. O teste verifica gradientes presentes/finitos nos parâmetros
treináveis, segundas derivadas finitas e atualização real pelo otimizador.

CUDA não foi executada por ausência de hardware. Em uma máquina CUDA, executar:

```bash
.venv/bin/python run_backend_check.py --method MLP --device cuda
.venv/bin/python run_backend_check.py --method HSWAP --device cuda
```

## Treinamentos clássicos

Dois passos em Re=20, width=8, depth=2; ambos retornaram 0:

```bash
.venv/bin/python run_classical.py --mode fixed --re 20 --smoke --width 8 --blocks 2 --device cpu --output results/backend_validation_20261208/classical_cpu
.venv/bin/python run_classical.py --mode fixed --re 20 --smoke --width 8 --blocks 2 --device mps --output results/backend_validation_20261208/classical_mps
```

CPU e MPS: loss final 0.5461862087249756, maior alteração de parâmetro
0.0015056878328323364. Foram salvos config, initial.pt, final.pt, checkpoint.pt,
history.csv e metrics.json, além de diagnósticos físicos em pontos independentes.

## Treinamentos híbridos

Os quatro comandos retornaram 0:

```bash
.venv/bin/python run.py --smoke --method HSWAP --pattern original --qubits 3 --layers 2 --width 6 --blocks 2 --mode trainable --device cpu --output results/backend_validation_20261208/hybrid_cpu_trainable
.venv/bin/python run.py --smoke --method HSWAP --pattern original --qubits 3 --layers 2 --width 6 --blocks 2 --mode frozen --device cpu --output results/backend_validation_20261208/hybrid_cpu_frozen
.venv/bin/python run.py --smoke --method HSWAP --pattern original --qubits 3 --layers 2 --width 6 --blocks 2 --mode trainable --device mps --output results/backend_validation_20261208/hybrid_mps_trainable
.venv/bin/python run.py --smoke --method HSWAP --pattern original --qubits 3 --layers 2 --width 6 --blocks 2 --mode frozen --device mps --output results/backend_validation_20261208/hybrid_mps_frozen
```

| Treino | Loss final | Maior alteração dos pesos quânticos | Operator size final |
|---|---:|---:|---:|
| CPU Trainable | 1.442100167274475 | 0.001505732536315918 | 2.1204895109454047 |
| MPS Trainable | 1.4421004056930542 | 0.001505732536315918 | 2.1204895109454056 |
| CPU Frozen | 1.4467562437057495 | 0 | 2.120193029825613 |
| MPS Frozen | 1.4467564821243286 | 0 | 2.120193029825613 |

Operator size inicial: 2.120193029825613 nos quatro treinos. Os pesos clássicos
mudaram em todos. Os checkpoints foram recarregados na CPU e comparados.
Todos salvaram `scrambling_history.csv`, métricas, histórico e checkpoints.

## Reprodução e próximos treinos

A validação completa foi executada com:

```bash
.venv/bin/python scripts/validate_backends.py --output results/backend_validation_20261208
```

Para repetir, escolha **outra pasta de saída**, pois resultados não são
sobrescritos. O script salva cada comando/returncode/log em
`validation_summary.json`. Ele rejeita `PYTORCH_ENABLE_MPS_FALLBACK=1`;
para reproduzir sem fallback use `unset PYTORCH_ENABLE_MPS_FALLBACK`.
Execute em um terminal com acesso ao Metal para incluir MPS.

Treino clássico usual (não executado nesta validação curta):

```bash
.venv/bin/python run_classical.py --mode fixed --re 20 --device mps --steps 10000 --output results/classical_re20_mps_new
```

Acrescente `--require-cfd` quando as referências reais estiverem preparadas.
Para CPU/CUDA, substitua `mps` pelo backend desejado. Configurações completas
continuam em `configs/classical.yaml` e `configs/experiment.yaml`.

Treino híbrido usual, com configuração científica atual preservada (não executado):

```bash
.venv/bin/python run.py --method HSWAP --pattern brick --mode trainable --device mps --output results/hybrid_brick_trainable_mps_new
.venv/bin/python run.py --method HSWAP --pattern brick --mode frozen --device mps --output results/hybrid_brick_frozen_mps_new
```

O grid foi apenas verificado com `--dry-run`, sem varredura:

```bash
.venv/bin/python run_classical_grid.py --dry-run --seeds 42 --widths 8 --blocks 2 --lrs 0.001 --steps 2 --device cpu --output-root /tmp/hybrid_cfd_grid_backend_check
```

Gerou um comando, retorno 0. `git diff --check` também retornou 0.

## Limitações remanescentes

- CUDA possui testes prontos, mas não foi validada em hardware nesta máquina.
- Os treinos de dois passos validam infraestrutura e autograd; não demonstram
  convergência ou acurácia CFD. As referências requeridas para comparação não
  estavam disponíveis. Nenhum teste final reservado foi consultado.
- Float64/complex128 continuam indisponíveis no MPS; treinamento MPS exige
  float32. Operator size continua uma análise CPU complex128 independente.
- O limite de oito qubits e a definição científica atual das topologias
  continuam preservados; nenhuma alegação nova de reprodução de Wu et al.
- Não foi executada varredura de hiperparâmetros ou treinamento prolongado.
