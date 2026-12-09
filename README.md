# Hybrid CFD Scrambling — projeto reproduzível (baseline clássica v1)

**Acompanhamento dos treinos:** [notebook da campanha](notebooks/acompanhar_campanha.ipynb).
O runner acrescenta código, métricas e gráficos ao terminar cada configuração;
o notebook não precisa ficar executando e não usa chamadas ao modelo.
Para refazer gráficos, selecione o kernel `.venv/bin/python`.
Dependências opcionais: `python -m pip install -r requirements-notebook.txt`.

Este projeto foi reorganizado a partir do ZIP `hybrid_cfd-main-2.zip`. O objetivo científico futuro é comparar scrambling quântico e treinabilidade em PINNs híbridas para Navier–Stokes 2D variando o número de Reynolds. **A primeira etapa reproduzível é a baseline clássica.** A implementação híbrida original está preservada (`run.py`, `run_sweep.py`, `method/torch_qnn.py`, `method/entanglement.py`, `utils/scrambling.py`), mas seu protocolo definitivo de comparação ainda NÃO foi validado contra a nova baseline.

## Campanha atual: um runner CFD e um runner PINN

O protocolo principal é **parametrizado em Re=10–50**. As variações ficam nos
YAMLs; não há uma etapa de otimização exclusiva em Re=20.

```bash
# CFD: geração, auditoria, malha, estabilidade e exportação pelo mesmo runner
.venv/bin/python run_cfd.py --config configs/campaigns/cfd.yaml
.venv/bin/python run_cfd.py --config configs/campaigns/cfd_audit.yaml
.venv/bin/python run_cfd.py --config configs/campaigns/cfd_mesh.yaml
.venv/bin/python run_cfd.py --config configs/campaigns/cfd_stability.yaml
.venv/bin/python run_cfd.py --config configs/campaigns/cfd_export.yaml

# PINN: triagem por grupo e análise pelo mesmo runner
.venv/bin/python run_classical.py --config configs/campaigns/pinn.yaml --dry-run
.venv/bin/python run_classical.py --config configs/campaigns/pinn.yaml --group sampling
.venv/bin/python run_classical.py --config configs/campaigns/pinn_analyze.yaml
```

No Mac, prefixe os comandos CFD por `/opt/homebrew/bin/openfoam` se o ambiente
não estiver ativado. A triagem requer referências aprovadas de treino/validação.
Re=45,48,50 não atingiram a tolerância do SIMPLE na campanha inicial; não são
tratados automaticamente como referências estacionárias válidas. O
[relatório técnico e protocolo](docs/CLASSICAL_CAMPAIGN.md) explica resultados,
limitações e os comandos de cada fase. Scripts antigos continuam como interfaces
de compatibilidade; os dois runners acima são os pontos de entrada principais.

## O que a baseline clássica resolve

- Domínio: canal 2D com cilindro fixo, comprimento **2,2 m**, altura **0,41 m**, cilindro de diâmetro **0,1 m**, centro `(0.2, 0.2) m`.
- Velocidade média na entrada: **0,2 m/s**, perfil parabólico; não deslizamento nas paredes/cilindro; pressão cinemática zero e gradientes de velocidade nulos na saída.
- EDP: Navier–Stokes incompressível *estacionária* em `(u,v,p)` com pressão **cinemática** em `m²/s²` e `nu = U_mean*D/Re`; a derivada em Re **não** entra no resíduo físico.
- PINN MLP com **Tanh**, três camadas ocultas e largura 64 por padrão. Entrada `(x,y,Re)` e saída `(u,v,p)` em unidades físicas. Mesmo em Re fixo, a entrada Re é constante, para conservar uma arquitetura comum com o modelo parametrizado e a híbrida.
- **Compatibilidade Re fixo:** permanece disponível para diagnóstico, com split espacial; não é o protocolo principal de ablação.
- **M2 paramétrico:** treino físico em Re = **10, 20, 30, 40, 50**; validação entre Reynolds em **15, 25, 35, 45**; teste reservado em **12, 22, 32, 38, 48**.
- A loss padrão é **physics-only**: `data.count_per_re: 0`. Quando existem campos CFD, a seleção de hiperparâmetros/checkpoints é **CFD-assisted**, portanto não se deve dizer que todo o protocolo dispensa dados CFD.
- `data/cfd/re*.npz` requer um CFD convergido independente, produzido pelo OpenFOAM; nenhum campo físico foi inventado ou fornecido artificialmente.

## 1. Instalar do zero (macOS ou Linux)

Recomendado **Python 3.11 ou 3.12** e ambiente novo:

```bash
unzip hybrid_cfd.zip
cd hybrid_cfd
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

CPU e MPS foram testados com Python 3.14/PyTorch 2.15, incluindo derivadas de segunda ordem. Use `--device auto` ou `--device mps` no Mac; MPS exige float32. CUDA é testada quando há hardware disponível.

## 2. Primeiro teste sem OpenFOAM / sem dados CFD

```bash
python run_classical.py --mode fixed --re 20 --device cpu --smoke \
  --output results/smoke_fixed
python run_classical.py --mode parametric --device cpu --smoke \
  --output results/smoke_parametric
```

Esse teste executa **2 passos**, grava `history.csv`, `initial.pt`, `checkpoint.pt`, `final.pt`, `metrics.json`, `config_used.json`. Se não há `re*.npz`, a validação CFD fica indisponível (`has_complete_validation_cfd=false`). O sucesso de um *smoke test* **não comprova** precisão física.

Se repetir o teste, use uma nova pasta `--output`, para não sobrescrever resultados.

## 3. Referências CFD reais

Para gerar tudo do início, em um ambiente com **Gmsh** e a versão de **OpenFOAM compatível com os arquivos do gerador** (scripts herdados visam a família OpenFOAM.com/ESI):

```bash
which gmsh gmshToFoam checkMesh simpleFoam postProcess
python run_cfd.py --re 10 12 15 20 22 25 30 32 35 38 40 45 48 50
python run_export.py --re 10 12 15 20 22 25 30 32 35 38 40 45 48 50
```

Cada caso OpenFOAM precisa terminar **convergido**; o exportador requer `config_used.json`, `resumo.json`, `U`, `p`, centros de célula `C` e volumes `V`, criando `data/cfd/re10.npz`, `re20.npz` etc. A versão nova de `run_export.py` tenta gerar `C` e `V` via `postProcess` se estiverem ausentes. Se falhar, confira a versão do OpenFOAM e os logs; **não** substitua campos ausentes por números sintéticos.

**Execução real:** Gmsh e OpenFOAM v2606 nativo foram utilizados. Os 14 casos foram preparados e executados; 11 atingiram a tolerância do SIMPLE. O término numérico não equivale a aprovação física. A exportação exige revisão rastreável de malha/estabilidade; confira `results/cfd_validation/cases.csv`.

## 4. Treinamento clássico verdadeiro

O modelo principal é paramétrico nos Reynolds de treinamento 10,20,30,40,50:

```bash
python run_classical.py --mode parametric --device cpu \
  --steps 10000 --lr 0.001 --width 64 --blocks 3 --seed 42 \
  --require-cfd --output results/classical/parametric_seed42
```

Treino `--require-cfd` falha rapidamente caso falte qualquer referência. Se quiser apenas experimentar a loss da PDE antes de produzir CFD, **retire** `--require-cfd`; o resultado será explicitamente marcado como *sem validação CFD*.

O checkpoint `best.pt` é escolhido pela **menor média MSE normalizada em validação** de velocidade e pressão (gauge de pressão alinhado apenas para cálculo do erro). Quando não existe CFD de validação, `final.pt` usa o **último passo**, não é um suposto 'melhor modelo'. A precisão física exige avaliação quantitativa posterior.

O treino pode ser retomado após uma interrupção (mesma configuração, mesmo orçamento total):

```bash
python run_classical.py --mode fixed --re 20 --device cpu \
  --steps 10000 --lr 0.001 --width 64 --blocks 3 --seed 42 \
  --require-cfd --output results/classical/fixed_re20_seed42 --resume
```

Checkpoints são escritos a cada 500 passos; interrupção após o último checkpoint descarta somente os passos intermediários não salvos. A referência CFD é identificada por SHA-256 e não pode ser alterada durante a retomada. Para alterar o número total de passos ou hiperparâmetros, inicie outro experimento.

## 5. Sweeps clássicos e sumário sem usar o teste

```bash
python run_classical_grid.py --mode fixed --re 20 --device cpu \
  --steps 10000 --widths 32 64 --blocks 3 --lrs 0.001 0.003 \
  --seeds 42 43 44 --require-cfd \
  --output-root results/classical_grid/fixed20

python run_classical_grid.py --mode parametric --device cpu \
  --steps 10000 --widths 32 64 --blocks 3 --lrs 0.001 0.003 \
  --seeds 42 43 44 --require-cfd \
  --output-root results/classical_grid/parametric

python run_classical_summary.py --root results/classical_grid
python run_classical_plot.py --root results/classical_grid
```

Arquivos gerados:

- `history.csv` — loss total, termos, learning rate e norma de gradiente por passo;
- `validation_history.jsonl` — escore e métricas por Re ao longo do treino (apenas se CFD disponível);
- `checkpoint.pt` — último estado para retomar; `best.pt` — melhor validação, quando disponível;
- `metrics.json` — seed, contagem de parâmetros, tempo, referências e métricas físicas independentes;
- `final.pt` — pesos selecionados **antes** de olhar o teste;
- `results/classical_validation_summary.csv` e `results/classical_losses.png` — sumário e curvas agregadas.

**Atenção:** a seleção pelo próprio CFD já torna a etapa de escolha de checkpoint supervisionada pelo campo de validação; deve ser feita igualmente nos métodos comparados.

## 6. Teste final (apenas depois de escolher a configuração)

```bash
python run_classical.py --final-test results/classical/fixed_re20_seed42 --device cpu
# ou
python run_classical.py --final-test results/classical/parametric_seed42 --selection results/classical_ablations/selection/frozen_selection.json --device cpu
```

Isso produz `test_metrics.json` **uma única vez**, sem alterar parâmetros. Não olhe o teste durante o sweep. Em Re fixo, o teste é o conjunto espacial reservado na própria referência Re=20; no paramétrico, são os **Re separados** 12, 22, 32, 38, 48. O modo paramétrico exige o manifesto `--selection`; congele a seleção pelo YAML `pinn_selection.yaml` antes do teste.

## 7. Tudo em sequência (requer OpenFOAM)

```bash
source .venv/bin/activate
DEVICE=cpu STEPS=10000 RUN_CFD=1 bash scripts/run_all_classical.sh
```

Isso verifica testes e referências antes de executar somente o grupo de ablação escolhido por `GROUP` (padrão: data), em modo paramétrico. O script para se a campanha CFD/exportação não passar; nenhuma referência recusada é usada no treino. `RUN_CFD=0` só deve ser usado se os dados OpenFOAM já existirem e forem confiáveis.

## 8. O que está pronto / o que ainda depende de validação

| Parte | Situação |
|---|---|
| EDP 2D estacionária e derivadas autograd | Implementadas e testadas com solução Poiseuille |
| MLP clássica com Re fixo e variável | Implementadas, smoke test executado |
| Seeds, checkpoints, retomada, logs | Implementados; retomada exige mesmos parâmetros |
| Split espacial fixo e teste final reservado | Implementados, testes automatizados |
| Exportação CFD real | Implementada, com gates de revisão física; OpenFOAM v2606 executado |
| Convergência física da PINN em Re=10–50 | **Não demonstrada**; depende dos dados e dos treinos completos |
| Circuitos quânticos e topologias do protótipo | Preservados; versão de comparação definitiva **ainda não alinhada** |
| Reprodução fiel da Fig. 2 de Wu et al. em Haar-SU(4) | **Não concluída**; é uma etapa separada |

### Sobre a parte quântica legada

`python run.py --smoke --method HSWAP --pattern brick --device cpu --output results/hybrid_smoke` executa um teste rápido do protótipo híbrido usando PyTorch. Esse teste não prova que as topologias/gates reproduzem o artigo e **não** constitui comparação justa com a nova baseline (checkpoints, amostragem e seleção precisam ser pareados depois). `method/quantum/circuits.py` pertence a outra implementação legada e requer PennyLane opcional (`requirements-optional-legacy-pennylane.txt`). Testes legados anteriores à reorganização ficam em `legacy_tests/`; a suíte `pytest` padrão contém apenas os testes do pipeline agora suportado.

## Referências e rastreabilidade

A implementação do protótipo é proveniente do ZIP fornecido pelo projeto. A ideia de scrambling é inspirada em Wu, Zhang e Zhai, *Scrambling ability of quantum neural network architectures*, **Phys. Rev. Research 3**, L032057 (2021), DOI: 10.1103/PhysRevResearch.3.L032057. O projeto CFD também dialoga com Trahan, Loveland e Dent, *Quantum Physics-Informed Neural Networks*, **Entropy 26**, 649 (2024). Nenhuma figura de reprodução do artigo é alegada pronta nesta versão.

## Default clássico baseado na literatura (v2)

O default individual em `configs/classical.yaml` usa 7 camadas de 100 neurônios,
Tanh, Adam a `1e-3` constante e 30 mil passos. É uma adaptação ao nosso problema,
com diferenças documentadas em [proveniência e plano](docs/LITERATURE_BASELINE.md).
Para as três seeds, usar o runner existente:

```sh
.venv/bin/python run_classical.py --config configs/campaigns/pinn_literature.yaml --dry-run
.venv/bin/python run_classical.py --config configs/campaigns/pinn_literature.yaml
```

Resultados v2 ficam em `results/classical_ablations/literature_v2`. A campanha
histórica `configs/campaigns/pinn.yaml` mantém a baseline v1 arquivada, seus hashes
e seus 99 resultados. O novo default ainda não resolve nem valida automaticamente
a conservação de massa; primeiro é necessário medir seus diagnósticos.

## Atualizar uma pasta `hybrid_cfd` existente sem trocar seu nome

Se a pasta já existe em `~/Research/hybrid_cfd`, descompacte o ZIP em `~/Research`:

```bash
cd ~/Research
unzip -o ~/Downloads/hybrid_cfd.zip
cd hybrid_cfd
```

Isso **sobrescreve arquivos de código com o mesmo nome**, mas **não apaga** `.git`, `.venv`, resultados e outros arquivos anteriores que não estejam no ZIP. Faça backup antes; se precisar de uma substituição absolutamente limpa, renomeie a pasta anterior e descompacte o ZIP no mesmo `~/Research`. Nesse segundo caso, `.git` permanece no backup e deve ser recuperado separadamente após verificar que não existe merge pendente.

### Apple MPS: simulação quântica sem tensores complexos

No MPS, `method/torch_qnn.py` mantém o vetor de estado em duas partes reais
(`float32`): real e imaginária. As operações unitárias, CNOTs, observáveis Z
e o autograd continuam no dispositivo MPS. Em CPU/CUDA, o código preserva o
backend complexo original. O caminho real foi comparado numericamente com o
complexo, incluindo derivadas de primeira e segunda ordem. Isso não substitui
o teste real no Mac, pois a cobertura de operações do PyTorch/MPS depende da
versão instalada. Não há fallback silencioso para CPU.

## CPU / CUDA / MPS: uma só seleção de dispositivo

A PINN clássica usa apenas operações reais do PyTorch. A escolha `--device auto`
prioriza CUDA, depois MPS e, por último, CPU. `--device mps` e `--device cuda`
**não** mudam silenciosamente para CPU. `float64` não é suportado no MPS.

O modelo e os dados devem estar no mesmo dispositivo. Não converta entradas
para CPU/MPS dentro do `forward`, pois isso quebra o autograd ou provoca mismatch.

Verificação real (segunda derivada e backward):

```bash
python run_backend_check.py --method MLP --device mps
python run_backend_check.py --method HSWAP --device mps
```

A primeira verifica a **PINN clássica**. A segunda verifica a parte **quântica**
state-vector; no MPS ela usa apenas operações reais e valida também a segunda derivada.
Se a segunda falhar, o erro é mostrado, sem fallback silencioso. Para CUDA,
substitua `mps` por `cuda`; para CPU, por `cpu`.

### Validação reproduzível de backends e treinamentos

O diagnóstico agora inclui forward, derivadas de primeira e segunda ordem,
backward, gradientes finitos, um passo Adam e scrambling inicial/final, sem
alterar os parâmetros durante a análise. O cálculo de scrambling usa
`weights.detach().cpu().to(torch.float64)`: a transferência ocorre antes do cast,
pois a conversão combinada MPS → CPU/double falha em algumas versões do PyTorch.
Somente o diagnóstico independente usa CPU; o treinamento fica no dispositivo
selecionado. Não habilite `PYTORCH_ENABLE_MPS_FALLBACK=1` para validar o backend.

Para executar a suíte e treinos curtos clássicos/híbridos Frozen e Trainable em
cada backend disponível, com logs, históricos e checkpoints:

```bash
unset PYTORCH_ENABLE_MPS_FALLBACK
.venv/bin/python scripts/validate_backends.py --output results/backend_validation_new
```

Use uma pasta de saída nova. Execute com acesso à GPU Metal para incluir MPS.
O script registra hardware indisponível, sem tratá-lo como aprovado. O smoke
híbrido mantém scrambling habilitado conforme a configuração e salva checkpoint.
Resultados desta máquina: **59 testes passaram; 20 ignorados por ausência de CUDA**.
CPU e MPS concluíram os treinos curtos, incluindo scrambling no HSWAP.

O [relatório de validação](docs/BACKEND_VALIDATION.md) contém os arquivos alterados,
as causas, comandos exatos, resultados e instruções para iniciar treinos completos.
A validação é da infraestrutura: a acurácia CFD em Re=20 permanece por demonstrar.
