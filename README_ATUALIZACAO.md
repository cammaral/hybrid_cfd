> **Documento legado:** descreve a implementação original; para executar a baseline integrada veja README.md e run_classical.py.

# Atualização — Etapa 1: MLP-PINN estacionária (Re = 20)

## Objetivo

Consolidar uma referência clássica forte antes de introduzir circuitos quânticos, dados esparsos ou novas formulações físicas. A rede mantém as entradas (x,y), as saídas (u,v,p), a ativação Tanh e a formulação de Navier–Stokes em variáveis primitivas. A referência OpenFOAM continua sendo utilizada para avaliação, mas não para a loss na configuração inicial.

O ZIP de atualização contém **somente arquivos novos ou alterados**, com caminhos relativos à raiz do repositório. Faça uma cópia ou commit da versão anterior e extraia o ZIP dentro da pasta `hybrid_cfd-main`, aceitando substituir os arquivos. Não apague `cases/`, `results/` ou `.venv/`. Os campos CFD brutos não estavam no ZIP original e não estão incluídos nesta atualização.

## 1. Arquivos modificados e motivos

| Arquivo | O que mudou | Por quê |
|---|---|---|
| `configs/pinn.yaml` | 0 dados supervisionados, 4.096 pontos internos, 128 entrada, 256 paredes, 256 cilindro, 128 saída; seeds independentes; validação a cada 500 passos | Começar com a física e maior cobertura espacial, sem alterar a rede |
| `data/reference.py` | Partição fixa 70/10/20; volumes V, quando disponíveis; geração de C/V sob lock; identificação dos arquivos | Evitar uso do teste na seleção; permitir métricas ponderadas pela área e evitar pós-processamento concorrente |
| `data/sampling.py` | Divisão exata entre paredes (diferença máxima de um ponto para n ímpar); pontos angulares equidistantes com deslocamento aleatório dependente da seed | Cobertura uniforme do contorno sem impor simetria à solução |
| `optimize/trainer.py` | Seed de colocação separada; avaliação periódica; histórico de validação; melhor checkpoint e último checkpoint; tempos de treino e avaliação separados | Comparações controladas entre modelos e acompanhamento da convergência real |
| `evaluation/metrics.py` | MAE, RMSE, L2 mantidos; máximo absoluto, NRMSE, métricas ponderadas e por região; seleção por split | Medir erros de campo e impedir que a densidade da malha determine sozinha a métrica global |
| `evaluation/physics.py` (novo) | Resíduos, erros de contorno, vazão, fluxo sólido, Cd/Cl e componentes de pressão/viscosidade, diferença de pressão | Verificar conservação e grandezas físicas que não fazem parte da loss |
| `run_pinn.py` | Integração, manifesto com protocolo stage1-v2, resultados de validação e comando explícito `--final-test` | Reservar o teste até a seleção final, preservar resultados antigos e manter a infraestrutura de sweeps |
| `tests/` | Testes de partições, volumes, métricas, quadratura, sementes, treino/retomada, runner e teste final; correção de defaults dos testes para CPU/seed escalar | Verificar automaticamente as novas funcionalidades sem depender do CFD real |
| `README.md` | Atualização das instruções que descreviam o protocolo anterior | Evitar documentação incompatível |

**Não alterados:** `equation/`, `optimize/losses.py`, `method/`, `run_cfd.py`, `cfd/`, `configs/equation.yaml`, notebooks e YAML híbrido específico. O YAML híbrido anterior continua sendo uma configuração legada; não o use como comparação direta da nova baseline sem alinhar amostragem, dados e treinamento. Não foram implementados Sobol, estratificação interior, L-BFGS, pesos adaptativos, variáveis mistas ou comprimento de recirculação.

## 2. Configuração inicial

| Parâmetro | Antes | Agora |
|---|---:|---:|
| Camadas ocultas × largura | 3×64 | 3×64 |
| Pontos internos | 1024 | 4096 |
| Entrada | 64 | 128 |
| Paredes (total) | 64 | 256 |
| Cilindro | 128 | 256 |
| Saída | 64 | 128 |
| Pontos supervisionados | 256 | 0 |
| Passos Adam | 10000 | 10000 |
| Learning rate padrão | 0,01 | 0,01 (varrer antes de selecionar) |
| Reamostragem | desativada | desativada inicialmente |
| Seed rede | 42–46 | 42–46 |
| Seed colocação | vinculada à rede | 1234 |
| Seed dados | 2025 | 2025 |
| Validação/teste | 0/20% | 10/20% |

Pesos unitários, escalas físicas, scheduler e precisão float32 foram preservados. O dispositivo padrão continua `mps` (Mac); use `--device cpu` ou `--device cuda` conforme o ambiente. Os valores propostos não são hiperparâmetros ótimos demonstrados.

## 3. Referência CFD e volumes

O caminho padrão continua `cases/re20_ogrid_m035_unlimited`. O caso deve conter `config_used.json`, `resumo.json` e o último tempo convergido com os campos ASCII U, p e, para avaliação, C e V. O campo p do OpenFOAM é cinemático; o reader mantém a conversão para Pa multiplicando pela densidade.

Com `require_volumes: true` (padrão novo), se C/V estiverem ausentes, o reader tenta gerá-los com as ferramentas do OpenFOAM. Não resolve o escoamento de novo. Se necessário, execute no ambiente OpenFOAM, na raiz do projeto:

```bash
postProcess -case cases/re20_ogrid_m035_unlimited -func writeCellCentres -latestTime
postProcess -case cases/re20_ogrid_m035_unlimited -func writeCellVolumes -latestTime
```

Verifique se o último diretório contém os campos `C` e `V`. Sem OpenFOAM local, copie esses arquivos do ambiente em que o CFD foi gerado. O loader exige os mesmos números de células e volumes positivos. A geração por `postProcess` não foi testada neste ambiente, pois OpenFOAM não está instalado aqui. Se quiser fazer um teste de software sem qualquer referência, use `data.case=null` e `data.count=0`; não interprete a ausência de métricas CFD como erro zero. Em configs legados sem `require_volumes`, as métricas ponderadas ficam explicitamente indisponíveis quando V não existe.

Não altere a referência durante as varreduras. A identidade registra caso, tempos, arquivos, tamanhos e mtimes; não é uma assinatura criptográfica. Os valores de referência reportados no README/notebook anterior são Cd=5,58134429, Cl=0,01061107 e delta p=0,11736449 Pa. Não entram na loss. O caso é baseado no DFG, mas tem saída de pressão prescrita/gradiente de velocidade nulo, não a saída natural exata do DFG.

## 4. Protocolo de validação

A divisão espacial é fixa, com 70% elegíveis para supervisão futura, 10% para validação e 20% reservados ao teste. Com `data.count=0`, nenhum ponto CFD entra no treinamento. Os conjuntos supervisionados continuam aninhados. Os índices são salvos em `data_indices.npz`; a identidade do protocolo foi modificada, portanto resultados antigos podem ficar em pastas com sufixos `__v2` etc., sem sobrescrita.

A cada 500 passos (e no último), calcula-se validação sem backpropagation nem alteração da rede. O escore de seleção é a média das três MSE adimensionais (u/U, v/U, p/(rho U²)), ponderadas pelo volume quando disponível. O menor escore seleciona o checkpoint; empate preserva o primeiro. Não há early stopping. `checkpoint.pt` guarda o último estado e permite retomar; `best_validation.pt` guarda o modelo selecionado (também armazenado no checkpoint principal para consistência na retomada). Se ampliar um treino, a avaliação feita no último passo do orçamento anterior permanece no histórico.

O treinamento é physics-only, **mas a seleção de hiperparâmetros/checkpoint é assistida por CFD**. Não alegar resolução totalmente independente de CFD para todo o processo de seleção. O teste espacial independente não demonstra generalização em Reynolds, geometria ou tempo. Não consultar o teste até congelar a configuração; não usar resultados do teste para retunar hiperparâmetros. A API `evaluate` mantém default `split='test'` por compatibilidade, mas o runner usa explicitamente `validation` durante o treino.

## 5. Métricas físicas e campos

- Resíduos adimensionais de momento x/y e continuidade em 8192 pontos internos independentes, seed fixa 98321. Não use essa seed como seed de treino. Erros de contorno em conjuntos separados, inclusive cada parede e os três termos de saída.
- Vazões por unidade de espessura, com integral da entrada, saída, fluxo líquido por todas as fronteiras e fluxo normal absoluto no sólido. Referência analítica Q=U H. Integração midpoint com 1024 pontos por fronteira.
- Cd e Cl via tensor físico de tensões, normal do cilindro para o fluido, pressão em Pa e viscosidade dinâmica rho*nu. Integral em 1024, 2048 e 4096 pontos angulares. São gravadas as três resoluções, adotando 4096 para o resultado principal; verifique a estabilidade da quadratura. Contribuições viscosas e de pressão são separadas.
- Delta p: diferença direta da rede nos pontos analíticos de frente e trás do cilindro.
- Erros globais e por região (anel R a 2R; esteira do ponto traseiro até x_c+8D, |y-y_c|<=1,5D), ponderados pelos volumes quando existentes. Isso aproxima a norma espacial no conjunto reservado, não uma integração exata de toda a malha. Regiões sem pontos recebem contagem zero e métricas vazias.
- O gauge de pressão é o fixado pela saída, sem ajuste posterior que esconda erro de contorno. Não se adiciona nenhuma dessas métricas à loss.

Os diagnósticos integrais estão limitados ao cilindro fixo estacionário. Em transiente são explicitamente marcados como indisponíveis; não foi implementada avaliação de forças dependentes do tempo. `training.evaluate_physics: true` ativa a avaliação final (padrão na MLP atual). Para testes rápidos ou redes híbridas legadas pode ser desativada.

## 6. Comandos de execução

Use a raiz do repositório. Os comandos abaixo assumem o ambiente Python ativo. No Mac, troque `cpu` por `mps` se desejar; em GPU NVIDIA use `cuda`.

### M0 — teste curto de software sem CFD (100 passos)

```bash
python run_pinn.py --device cpu --seeds 42 --steps 100 \
  --sweep 'data.case=[null]' \
  --sweep 'training.learning_rate=[0.001]'
```

### M0 — teste curto com referência real (100 passos)

Use depois de verificar o caso CFD/volumes. Para não confundir o teste curto com a varredura posterior, mude o learning rate apenas na varredura ou use `--resume` para ampliar o mesmo orçamento.

```bash
python run_pinn.py --device cpu --seeds 42 --steps 100 \
  --sweep 'training.learning_rate=[0.001]'
```

### M1 — primeira varredura (18 combinações)

```bash
python run_pinn.py --device cpu --seeds 42 43 44 \
  --sweep 'training.learning_rate=[0.0001,0.0005,0.001,0.003,0.005,0.01]' \
  --dry-run
```

Para executar de fato, retire `--dry-run`. Se já executou M0 com a mesma identidade, inclua `--resume` (continua o treino curto correspondente e inicia as demais configurações). O scheduler usa passos absolutos. `--jobs N --threads M` permite ajustar paralelismo em CPU. Evite várias execuções simultâneas na mesma GPU sem medir memória.

Após M1, escolha uma faixa de LR com base na validação, resíduos e estabilidade entre seeds. Depois teste sucessivamente número de pontos (1024, 2048, 4096, 8192, 16384), estratégias de amostragem, grade de larguras (16,32,64,128) e profundidades (2,3,4), orçamento de treino e precisão. Não faça o produto cartesiano de todas as investigações imediatamente. Confirme a configuração escolhida com as cinco seeds 42–46. Somente depois faça dados esparsos e modelos híbridos.

### Teste final (após seleção)

```bash
python run_pinn.py --final-test 'results/re20_steady/PASTA_DA_EXECUCAO' --device cpu
```

Substitua a pasta pelo caminho real mostrado pelo runner. Usa o melhor checkpoint da validação salvo no checkpoint principal; verifica a partição e a identidade da referência. Gera `test_metrics.json` e `test_evaluation.npz`. Não treina nem modifica o checkpoint. Se o teste já existir, o runner não recalcula; não permite ampliar o treinamento naquela pasta depois do teste. Não mova os arquivos da referência sem considerar que a identidade guarda caminhos absolutos. Checkpoints PyTorch devem ser carregados somente de fontes confiáveis.

## 7. Arquivos de resultados

| Arquivo | Significado |
|---|---|
| `history.csv` | Loss total e componentes a cada passo, antes da atualização |
| `validation_history.csv` | Evolução do erro de validação pós-atualização |
| `checkpoint.pt` | Último estado, otimizador, scheduler, RNG e histórico |
| `best_validation.pt` | Modelo com menor escore de validação |
| `metrics.json` | Validação do modelo selecionado (não teste) |
| `last_validation_metrics.json` | Validação do último modelo |
| `evaluation.npz` | Previsões e referência da validação do modelo selecionado |
| `physics_metrics.json` | Diagnósticos físicos do mesmo modelo selecionado |
| `run.json` | Identidade, contagens, parâmetros treináveis, passo selecionado e tempos |
| `test_metrics.json`, `test_evaluation.npz` | Somente após chamada explícita do teste final |

O notebook anterior de plots continua consumindo `metrics.json` e `evaluation.npz`; para esta atualização, esses arquivos representam **validação**, não teste. Filtre as execuções pelo protocolo e pela configuração, evitando misturar com resultados antigos. Tempo de treinamento é o tempo acumulado dos passos (inclui amostragem e cálculos/checagens do passo); avaliações têm tempo separado, não inclui todas as despesas de I/O ou criação do modelo.

## 8. Testes e limitações da entrega

Verificado localmente em CPU, PyTorch 2.10.0+cpu:

- 20 testes da bateria clássica passaram, incluindo testes anteriores e os novos testes `test_stage1.py`.
- Verificações analíticas de força de pressão constante/linear e vazão de Poiseuille (este campo não satisfaz a parede do cilindro, o teste detecta o fluxo sólido).
- Treino com referência sintética, partições disjuntas, pesos conhecidos, retomada de checkpoint, validação sem alterar o treino e teste final separado.
- Dry-run M1 gerou as 18 combinações.
- Smoke test da MLP 3×64, 4096 pontos internos, 100 passos, CPU, sem dados CFD: ver log incluso no ZIP.

Para reproduzir a bateria clássica sem PennyLane:

```bash
python - <<'PY'
import unittest, sys
from pathlib import Path
sys.path.insert(0, 'tests')
names = [p.stem for p in sorted(Path('tests').glob('test_*.py'))
         if p.stem not in ('test_circuits', 'test_hybrid', 'test_integration')]
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
sys.exit(not result.wasSuccessful())
PY
```

A suíte quântica não foi executada com sucesso porque PennyLane não está instalado neste ambiente. Não foram executados os 18 treinamentos completos, OpenFOAM nem avaliação contra campos CFD reais. Não há alegação de convergência da MLP ou validação física do escoamento. Antes de introduzir HQPINNs, examine as curvas de validação, erros dos campos e conservação, incluindo Cd/Cl e delta p. Os resultados poderão exigir revisão de amostragem ou otimização.
