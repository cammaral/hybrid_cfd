# Atualização da Etapa 1

O protocolo atual começa com a MLP sem supervisão CFD. Consulte [README_ATUALIZACAO.md](README_ATUALIZACAO.md) para mudanças, motivos, comandos, critérios e limitações. As saídas de execuções anteriores não devem ser misturadas com as novas.

# CFD de um cilindro fixo

Um script Python, um arquivo de parâmetros e casos OpenFOAM independentes.
O script CFD usa apenas a biblioteca padrão do Python 3. A PINN e os notebooks
usam o ambiente `.venv` do projeto, conforme as instruções abaixo.

## Rodar

Instale Gmsh e **OpenFOAM.com/ESI** (testado com v2606).
No Linux, ative o ambiente OpenFOAM no terminal. No macOS, o script detecta
`openfoam` do OpenFOAM.app quando os executáveis não estão no PATH.
A distribuição Foundation não está contemplada neste script.

```bash
python3 run_cfd.py                         # Re=20, estacionário
python3 run_cfd.py --re 30                  # outro Reynolds estacionário
python3 run_cfd.py --re 100 --mode transient
```

Cada execução exige uma pasta nova, para evitar misturar resultados:

```bash
python3 run_cfd.py --re 20 --case cases/re20_base
python3 run_cfd.py --re 20 --mesh-scale 0.7 --case cases/re20_fina
python3 run_cfd.py --re 20 --mesh-scale 0.5 --case cases/re20_muito_fina
python3 run_cfd.py --re 100 --mode transient --end-time 80 --case cases/re100_longa
python3 run_cfd.py --re 20 --prepare-only --case cases/inspecao
```

A pasta padrão é `cases/re20_steady` ou `cases/re100_transient`.
`--prepare-only` só gera dicionários e geometria, sem malha nem solver.
Para rodar depois, use uma nova pasta sem essa opção.
`--config outro.json` permite manter diferentes conjuntos de parâmetros.

## Modelo e parâmetros

OpenFOAM resolve Navier–Stokes incompressível por **volumes finitos**, em 2D,
laminar, com cilindro e paredes fixos. Não usa diferenças finitas.
A geometria inicial segue o canal DFG: 2.2 × 0.41 m, cilindro de diâmetro 0.1 m
centrado em (0.2, 0.2) m. Uma única camada em z tem faces `empty`.
Entrada parabólica constante no tempo: Umax = 1.5 Umean; paredes sem deslizamento.
Saída: pressão cinemática zero e gradiente de velocidade zero.
**Essa saída difere da tração natural do benchmark oficial**; resultados não devem
ser apresentados como reprodução exata do benchmark sem estudar essa diferença.

Re = Umean × D / nu. Ao mudar `reynolds`, o script recalcula `nu`, mantendo
`mean_velocity` e a geometria. Re=20 dá nu=0.001 m²/s; Re=100 dá nu=0.0002 m²/s.
Isso não é o mesmo experimento dimensional que manter nu e aumentar a velocidade.
Os campos OpenFOAM `p` são pressão cinemática [m²/s²]; pressão em Pa é rho × p.

Todos os parâmetros ficam em `parametros.json`:

| Grupo | Parâmetros | Significado |
|---|---|---|
| Física | `reynolds`, `mean_velocity`, `density` | Re, velocidade média (m/s), densidade (kg/m³) |
| Geometria | `length`, `height`, `center_x`, `center_y`, `diameter`, `thickness` | Comprimentos em metros |
| Malha | `mesh_far`, `mesh_cylinder`, `refinement_distance` | Tamanhos e alcance do refinamento em metros |
| Estacionário | `max_iterations`, `residual_tolerance` | Limite de iterações SIMPLE e tolerância dos resíduos externos |
| Transiente | `end_time`, `delta_t`, `max_delta_t`, `max_courant` | Duração, passo inicial, teto do passo (s), teto de Courant |
| Escrita | `write_interval` | Intervalo máximo em segundos para campos transientes (ajustado para escrever no tempo final); estacionário escreve a cada 100 iterações e ao convergir |
| Solver | `mode` | `steady`: simpleFoam; `transient`: pimpleFoam |

O transiente usa integração `backward`, passo adaptativo e PIMPLE (3 correções
externas, 2 de pressão). A advecção usa linearUpwind com gradiente limitado.
Os solvers lineares usam tolerância absoluta 1e-10. Em estacionário,
`residual_tolerance` controla a convergência externa, não a tolerância linear.
No transiente, esse parâmetro não encerra a simulação; chegar ao tempo final
não comprova regime periódico ou resolução temporal suficiente.
O script exige transiente acima de Re=40 por precaução operacional: esse valor
não representa um limiar físico universal. A faixa aceita é 0 < Re <= 200;
é um limite de escopo do modelo 2D laminar, não garantia de validade física.

## Como avaliar se a conta está bem feita

O script verifica automaticamente:

1. Gmsh, conversão e solver terminam sem erro.
2. `checkMesh -allGeometry -allTopology` informa `Mesh OK.`.
3. Em estacionário, SIMPLE confirma convergência; em transiente, o tempo final é atingido.
4. Fluxo líquido relativo final: |Qin + Qout| / |Qin| <= 1e-4.

Ainda são necessários estudos físicos e numéricos:

- **Malha:** pelo menos três refinamentos (`--mesh-scale 1`, `0.7`, `0.5`),
  comparando Cd, Cl e diferença de pressão frente/trás. A malha inicial é
  triangular extrudada com refinamento junto ao cilindro; não há camada limite
  dedicada. Refinar e comparar forças é indispensável.
- **Tempo:** no transiente, reduzir `delta_t` e `max_delta_t` pela metade e
  comparar média de Cd, amplitude de Cl e frequência depois do transiente inicial.
  Conferir o Courant real no log. Aumentar `end_time` até ter várias oscilações estáveis.
- **Referência:** comparar com os dados DFG de Re=20 ou Re=100, usando as mesmas
  definições de Re e coeficientes e considerando a diferença de saída.
- **Estabilidade:** conferir históricos de forças, resíduos e balanço de massa,
  não apenas a última amostra. Uma tolerância apertada sozinha não valida o CFD.

Nenhum relatório automático afirma que o caso está fisicamente validado.

## Saídas

Dentro de cada caso:

- `config_used.json`: parâmetros efetivamente usados, viscosidade e solver.
- `log.gmsh`, `log.gmshToFoam`, `log.checkMesh`, `log.solver`: execução real.
- `resumo.json`: término/convergência e balanço de massa final.
- `postProcessing/coefficients/0/coefficient.dat`: histórico de Cd, Cl e demais coeficientes (colunas no cabeçalho).
- `postProcessing/flux_inlet` e `flux_outlet`: vazão volumétrica (normais externas; entrada negativa).
- Pastas numéricas: campos nativos U e p; `constant/polyMesh`: malha.
- `case.foam`: abrir no ParaView para ver campos, malha e extrair pressão.

Cd e Cl são normalizados por 0.5 rho Umean² D × thickness.
Não há interpolação para uma grade artificial nesta etapa.

Referências:
- [DFG Re=20, geometria e condições](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html)
- [Catálogo DFG, incluindo Re=100 periódico](https://wwwold.mathematik.tu-dortmund.de/~featflow/beta/en/benchmarks/cfdbenchmarking.html)
- [OpenFOAM: controle adaptativo de tempo](https://api.openfoam.com/2606/classFoam_1_1functionObjects_1_1setTimeStepFunctionObject.html)

## Verificação executada nesta versão

OpenFOAM.com v2606 + Gmsh, execução real:

- `cases/teste_re20`: 11.788 células, checkMesh aprovado, SIMPLE convergiu em
  1.120 iterações; erro relativo de massa 1.89e-11; Cd final 5.58132 e Cl 0.0100951.
- `cases/teste_re100_curto`: mesma malha, pimpleFoam chegou a 0.05 s;
  erro relativo de massa 3.66e-13 e campos finais escritos.
  É somente uma verificação de funcionamento, não um resultado em regime periódico.

Os casos, logs e campos estão disponíveis nessas pastas. Os estudos de malha,
de passo de tempo e de comparação física ainda não foram executados.

## PINN: configuração, treinamento e resultados

A PINN está implementada separadamente do CFD, com análise em `plots_pinn.ipynb`.

```text
configs/equation.yaml        parâmetros físicos e domínio
configs/pinn.yaml            modelo, amostragem, supervisão e treinamento
equation/cylinder.py         geometria, entrada parabólica e normalização
equation/navier_stokes.py    resíduos de momento e continuidade
data/sampling.py            interior, contornos e condição inicial
data/reference.py           leitura dos campos nativos e partição de dados
method/classical/mlp.py      MLP
method/quantum/circuits.py   circuitos basic, strong e hea
method/hybrid/hnn.py         topologias pre, post e both
optimize/losses.py           termos da loss
optimize/trainer.py          treinamento e checkpoint
evaluation/metrics.py       métricas nos pontos reservados
run_pinn.py                 runner
```

Use o ambiente `.venv` do projeto, com PyTorch, NumPy e PyYAML.
Modelos híbridos/quânticos também precisam de PennyLane.

```bash
# Teste curto do fluxo; não é um treino convergido.
.venv/bin/python run_pinn.py --steps 10

# Orçamento completo configurado no YAML.
.venv/bin/python run_pinn.py

# Continuar de um checkpoint ou ampliar o orçamento da mesma configuração.
.venv/bin/python run_pinn.py --resume --steps 20000

# Repetir do zero em uma pasta NOVA, preservando a execução anterior.
.venv/bin/python run_pinn.py --rerun

# Outros arquivos de configuração.
.venv/bin/python run_pinn.py --equation configs/equation.yaml --pinn configs/pinn.yaml
```

Por padrão, um resultado concluído com orçamento suficiente é **pulado**.
Uma execução incompleta, ou com orçamento menor que o solicitado, exige
`--resume` ou `--rerun`. Se a execução foi interrompida antes do primeiro
checkpoint, use `--rerun`. `save_every` controla a frequência do checkpoint.
O lock do sistema impede duas execuções simultâneas na mesma pasta e é
liberado automaticamente ao encerrar o processo. O runner utiliza `fcntl`,
portanto é destinado a macOS/Linux (ou WSL).

### O que alterar

- **Equação:** Reynolds, geometria, velocidade média, densidade, modo e tempo
  final em `configs/equation.yaml`. A viscosidade é calculada por Umean D/Re.
- **Rede:** `model.kind: mlp`, `hybrid` ou `quantum` em `configs/pinn.yaml`.
  A saída é sempre `(u,v,p)`; a entrada é `(x,y)` ou `(x,y,t)`.
- **Híbrido:** `pre` = MLP→Q→linear; `post` = linear→Q→MLP;
  `both` = MLP→Q→MLP. `blocks` conta os slots da base: um quântico e
  `blocks-1` camadas ocultas clássicas. Reuploading repete as mesmas features
  clássicas antes de cada camada variacional quântica.
- **Quântico:** projeção linear→circuito→saída linear. `hidden`, `blocks` e
  `activation` não alteram esse modelo. Não há MLP oculta nesse caso.
- **Supervisão:** `data.count: 0`, um inteiro ou `all`. Mesmo com zero dados,
  Navier–Stokes e continuidade permanecem obrigatoriamente ativos: é sempre PINN.
- **Referência:** `data.case` aponta para um caso CFD concluído e compatível.
  O reader verifica Reynolds, modo, viscosidade, geometria e densidade.
  `case: null` e `count: 0` permitem treinar sem referência, mas não produzir
  erros contra CFD. O reader pode chamar `postProcess` para obter C e, com `require_volumes: true`, V,
  se ainda não estiverem salvos.
- **Transiente:** selecione `mode: transient`, ajuste `end_time` e use um CFD
  compatível. `data.times` aceita `latest` ou nomes de pastas como
  `['0.5', '1', '1.5', '2']`. O intervalo da equação deve conter esses tempos.
- **Seeds:** `training.seed` controla inicialização; `sampling.seed` controla
  colocação; `data.seed` controla a partição fixa treino/validação/teste.
  Para comparar arquiteturas, mantenha as duas últimas seeds iguais.

O `parametros.json` e o `run_cfd.py` existentes continuam controlando a geração
CFD. Seus parâmetros físicos precisam corresponder a `equation.yaml`;
incompatibilidades são rejeitadas, não ajustadas silenciosamente.

### Loss e normalização

As coordenadas físicas são transformadas para [-1,1] dentro do grafo.
As saídas são escaladas por Umean, Umean e rho Umean², retornando m/s e Pa.
Autograd aplica os fatores da regra da cadeia às derivadas.

A loss soma momento x, momento y, continuidade, entrada parabólica, paredes,
cilindro, saída e dados (u, v e p separadamente). Todos os termos usam escalas
adimensionais. A saída coincide com o CFD atual: ux=0, vx=0 e p=0.
No transiente, acrescenta-se a condição inicial de velocidade zero no interior,
igual ao caso CFD gerado a partir de repouso; não se impõe pressão inicial.
Não usar essa condição inicial para uma janela começando de um escoamento já
estabelecido: esse caso exigirá carregar o estado inicial correspondente.

`resample_every: 0` fixa a colocação. Um inteiro positivo reamostra no intervalo
configurado; a sequência é determinística por seed e passo absoluto, inclusive
após retomada. Treinamento full-batch, Adam/AdamW e decaimento opcional do LR.
O histórico registra as losses **antes** da atualização de cada passo.

### Como os resultados são identificados

Exemplo:

```text
results/re20_steady/mlp_h64_b3_tanh_n0_seed42_lr0.001/
├── equation.yaml        configuração física efetivamente usada
├── pinn.yaml            configuração da PINN efetivamente usada
├── run.json             identidade, status, parâmetros treináveis e contagens
├── reference.json       origem, tempos e identificação dos arquivos CFD
├── data_indices.npz     índices de treino, supervisão, validação e teste
├── checkpoint.pt        modelo, Adam, scheduler, RNG e histórico
├── history.csv          todos os passos e termos da loss
├── validation_history.csv  evolução da validação (com referência CFD)
├── best_validation.pt   checkpoint selecionado pela validação
├── metrics.json         métricas de validação do checkpoint selecionado
├── last_validation_metrics.json  métricas do último checkpoint
├── physics_metrics.json métricas físicas independentes
└── evaluation.npz       coordenadas, referência e previsões da validação em SI
```

Híbridos/quânticos acrescentam ao nome circuito, qubits, profundidade e
reuploading; híbridos incluem a posição. **Os nomes não usam hash.**
O runner compara as configurações completas e a identificação dos arquivos CFD
salvos. Se outro parâmetro mudou e o nome principal coincide, cria `__v2`,
`__v3` etc. A mesma configuração usa a pasta existente; `--rerun` acrescenta
uma data/hora. Cada seed tem sua própria pasta, com `seed42`, `seed43` etc.
Mudanças no código não criam outra versão automaticamente: se você alterar a
implementação, use `--rerun` para treinar novamente.
O orçamento pode aumentar com `--resume`; o YAML salvo registra o orçamento atual.
`.lock` é um arquivo interno de controle de concorrência.

```bash
# Uma execução por seed, com a mesma configuração e partição de dados.
.venv/bin/python run_pinn.py --seeds 42 43 44
# Ampliar/continuar os testes curtos já salvos dessas seeds.
.venv/bin/python run_pinn.py --seeds 42 43 44 --resume
```

Seeds ainda sem resultado começam normalmente, inclusive quando `--resume` é
usado em uma lista com seeds já existentes. O checkpoint é retomado somente
nas seeds com execução correspondente.

O conjunto de avaliação é reservado **antes** da seleção de supervisão.
`all` significa todos os pontos elegíveis de TREINO, excluindo validação e teste.
Com a mesma seed de dados, seleções menores são subconjuntos das maiores.
As métricas de rotina são de validação; o teste final exige `--final-test PASTA`.
Nenhuma dessas partições espaciais afirma generalização para outro Reynolds ou tempos ausentes da referência.
Se a norma de um campo de referência for praticamente zero, seu L2 relativo
é `null`; MAE e RMSE continuam disponíveis.

### Testes desta implementação

```bash
MPLCONFIGDIR=/tmp/hybrid_mpl .venv/bin/python -m unittest discover -s tests -v
```

Os testes verificam equações com soluções analíticas, regra da cadeia,
amostragem, ausência de sobreposição treino/teste, perdas, derivadas de segunda
ordem dos modelos, retomada idêntica ao treino contínuo e regras de salvamento.
Execuções curtas servem para verificar o código; não comprovam convergência ou
validação física da PINN.

## Notebook de plots da PINN

Abra `plots_pinn.ipynb` com o kernel `.venv` e execute de cima para baixo.
Na primeira célula, configure `EQUACAO`, `PINN` e `SEEDS`.
O notebook importa `evaluation/plots.py` e só lê arquivos salvos; não treina,
não carrega pesos e não chama o OpenFOAM.

- Curvas de loss por seed (`TERMO_LOSS`).
- Métricas u/v/p por seed, média e desvio amostral (`METRICA`).
- CFD, previsão e erro absoluto para módulo da velocidade, u, v ou pressão
  (`CAMPO`), em uma seed (`SEED_CAMPO`) ou média das seeds (`None`).
- No transiente, `TEMPO=None` usa o último instante disponível nos arquivos
  de avaliação; um número escolhe outro instante salvo.

A seleção compara os YAMLs completos, ignorando apenas seed de treino, destino
e orçamento. Se houver repetições, escolhe a concluída com mais passos; em
empate, a mais recente. Seeds ausentes são informadas. A média/desvio só usa
seeds encontradas e exige o mesmo orçamento e referência. Com uma única seed,
não estima desvio. Os mapas usam os pontos reservados da avaliação, sem
interpolar e sem inferir em uma grade nova.

## Grades de parâmetros e seeds em paralelo

O runner aceita listas diretamente em campos escalares da config, por exemplo:

```yaml
model:
  hidden: [32, 64]
training:
  seed: [42, 43, 44]
  learning_rate: [0.001, 0.003]
runtime:
  jobs: 2
  threads_per_job: 1
```

Edite esses campos no YAML completo; os demais parâmetros continuam necessários.
Este exemplo produz **12 treinos**, executando até **2 simultaneamente**.
`jobs: 1` executa todos em sequência. Cada processo tem sua própria seed,
modelo, otimizador, histórico e pasta de resultados.

Outra opção é manter valores escalares no YAML e preencher o bloco opcional:

```yaml
sweep:
  training.seed: [42, 43, 44]
  model.hidden: [32, 64]
  training.learning_rate: [0.001, 0.003]
```

Ou passar tudo ao rodar:

```bash
# Só mostra as combinações: não cria resultados nem treina.
.venv/bin/python run_pinn.py --seeds 42 43 44 \
  --sweep 'model.hidden=[32,64]' \
  --sweep 'training.learning_rate=[0.001,0.003]' --dry-run

# Executa até dois treinos ao mesmo tempo.
.venv/bin/python run_pinn.py --seeds 42 43 44 \
  --sweep 'model.hidden=[32,64]' \
  --sweep 'training.learning_rate=[0.001,0.003]' --jobs 2 --threads 1 --resume
```

As opções da linha de comando prevalecem sobre `sweep`, que prevalece sobre as
listas diretamente nos parâmetros. Combinações duplicadas são removidas.
`data.times` é uma exceção: sua lista significa os tempos que uma mesma PINN
vai usar, sem dividir a execução. Para variar conjuntos de tempos, use
`sweep: {data.times: [['0.5', '1'], ['1.5', '2']]}`.
Os parâmetros físicos podem variar usando chaves como `equation.reynolds`.
Cada combinação precisa de uma referência CFD compatível; o runner não gera
novos casos CFD nem combina automaticamente Reynolds com pastas de referência.

Cada execução salva apenas seus valores efetivos, escalares. Parâmetros extras
variados também entram de forma legível no nome da pasta; sem hash.
O orçamento de passos, quando ele próprio é uma grade, identifica experimentos
separados. Já `--steps 20000 --resume` amplia o orçamento da mesma combinação.
Os resumos de cada grade ficam em `results/sweeps/sweep_DATA_HORA.json`, com
parâmetros, status, pasta, processo e erros. Uma falha não interrompe as outras
combinações; o comando termina com código de erro se alguma falhar.

No notebook `plots_pinn.ipynb`, use `SEEDS` para escolher as seeds e `PARAMETROS`
para fixar a combinação que será comparada, por exemplo:

```python
SEEDS = [42, 43, 44]
PARAMETROS = {"model.hidden": 64, "training.learning_rate": 0.001}
```

Assim, modelos ou problemas físicos diferentes não são misturados na média
entre seeds. `runtime.jobs` e `threads_per_job` só controlam a execução, não
alteram a identidade do experimento.

## Revisão da referência CFD — O-grid

A malha padrão em `parametros.json` agora usa `mesh_type: "ogrid"`:
quadriláteros organizados na região próxima ao cilindro e triângulos no restante
 do canal, extrudados em uma única camada. A geometria e as condições físicas
não mudam. O objetivo é resolver os gradientes e as forças na parede com mais
regularidade que a antiga malha totalmente triangular.

`mesh_type: "triangular"` preserva a geração anterior. Arquivos antigos sem
esse campo também usam a geração triangular, para compatibilidade.
A tolerância padrão passou a 1e-9 e o teto a 8.000 iterações. O solver encerra
antes quando converge. Os casos antigos foram preservados para comparação.

Os casos revisados são `cases/re20_ogrid_m07`, `re20_ogrid_m05` e
`re20_ogrid_m035`; `comparar_malhas_cfd.ipynb` compara esses três níveis.
Para reproduzir do zero, escolha uma pasta nova:

```bash
.venv/bin/python run_cfd.py --re 20 --mode steady --mesh-scale 0.35 --case cases/re20_ogrid_m035_novo
```

A saída continua sendo pressão fixa e velocidade com gradiente normal zero.
Esta aproximação de saída é distinta da tração natural DFG. A proximidade dos
coeficientes e a convergência de malha são evidências numéricas, não uma
identidade matemática das duas formulações. `physically_validated` não é
ativado automaticamente.

Na O-grid, `mesh_cylinder` controla a discretização angular e radial junto ao
cilindro, e `mesh_far` controla a região externa. `refinement_distance` é usado
apenas pela malha triangular antiga. O tamanho da região quadrilateral é
calculado a partir do diâmetro e da distância às paredes.

### Resultado final da revisão Re=20

O ajuste final preserva geometria, entrada e saída e usa `grad(U) Gauss linear`
no estacionário, sem o limitador aplicado antes. `velocity_gradient: "auto"`
seleciona esse esquema em `steady` e mantém `cellLimited Gauss linear 1` no
transiente. Também é possível definir explicitamente uma dessas duas opções
ou `leastSquares`. O esquema efetivo fica em `config_used.json`.

A comparação final utiliza a MESMA configuração numérica em três níveis:

- `cases/re20_ogrid_m07_unlimited`: 17.548 células.
- `cases/re20_ogrid_m05_unlimited`: 34.216 células.
- `cases/re20_ogrid_m035_unlimited`: 68.920 células; referência recomendada para Re=20.

Na mais fina: Cd=5.581344286533, Cl=0.01061106535037 e
Delta_p=0.11736449108073066 Pa. Erros contra o DFG: 0.0324%, 0.0742% e
0.1325%, respectivamente. Mudanças entre as duas mais finas: 0.0241%,
0.6397% e 0.2052%. Diferenças L2 dos campos na grade de comparação:
u=0.1372%, v=0.6098%, p=0.5216%. Os três casos convergiram a 1e-9.

O notebook foi executado e salvo com esses resultados.
`results/cfd_validation/summary.json` e `summary.csv` registram a comparação;
`attempts.json` guarda as tentativas, inclusive as que pioraram os resultados.
Os refinamentos antigos com limitador, incluindo o de 135 mil células,
pertencem a OUTRA configuração numérica e não são misturados nesta sequência.
O resultado satisfaz o critério prático de 1% adotado nesta revisão; não é uma
estimativa formal de incerteza por GCI nem reprodução exata da saída natural DFG.
