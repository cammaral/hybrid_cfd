# Campanha clássica parametrizada Re=10–50

## Interface e escopo

Dois pontos de entrada principais: **`run_cfd.py`** e **`run_classical.py`**.
As ações, grupos e variações são definidos em YAML. Os scripts preexistentes
continuam disponíveis por compatibilidade; não há um novo executável por ablação.
Os módulos existentes de treino, rede, resíduo e referências foram reaproveitados.
As rotinas novas ficam nos pacotes `cfd/` e `classical/`.

A geometria, as condições de contorno e o simulador quântico foram preservados.
Não foi executado experimento quântico grande, alterada versão de biblioteca,
publicado commit ou removido resultado anterior. Não foi criada outra cópia do
projeto. As diferenças Git preexistentes não representam todas mudanças desta etapa.

## Divisão científica

| Uso | Reynolds |
|---|---|
| Supervisão e colocação discreta | 10,20,30,40,50 |
| Validação e seleção | 15,25,35,45 |
| Teste reservado | 12,22,32,38,48 |

`collocation: train_discrete` escolhe somente os Re de treinamento;
`collocation: uniform` amostra continuamente em [10,50]. A segunda opção não lê
campos CFD reservados. A supervisão usa exclusivamente `cfd_train`.

A PINN principal é `(x,y,Re) → (u,v,p)`, MLP 64×3, Tanh e Adam. Re fixo permanece
como compatibilidade/diagnóstico e não é uma fase de otimização para selecionar
a arquitetura paramétrica. Todos os modelos usam a mesma geometria e definições
físicas, que poderão ser reutilizadas na comparação híbrida.

## Consistência física

Canal 2,2×0,41 m; cilindro D=0,1 m centrado em (0,2;0,2) m; U médio=0,2 m/s.
OpenFOAM e PINN usam `nu=U_mean*D/Re`, portanto nu=0,002 em Re=10,
0,0006666666667 em Re=30 e 0,0004 m²/s em Re=50.

A entrada é `6 U_mean y(H-y)/H²`, com U máximo=0,3 m/s. Paredes e cilindro são
no-slip. A saída OpenFOAM usa p=0 e U zeroGradient; a PINN penaliza p=0 e as
derivadas du/dx,dv/dx. p é **cinemático**, m²/s², em ambos; densidade é aplicada
somente quando necessária nas forças. A pressão de referência é alinhada por
uma constante ponderada pelos volumes nas métricas, sem alterar campos CFD.

As coordenadas externas continuam físicas; a transformação das entradas fica
no grafo. O resíduo usa derivadas espaciais, sem derivar a PDE em Re. Escalas:
U para u/v, U² para p, U²/D para momentum e U/D para continuidade. Todos os
termos de loss são médias, com contribuições físicas separadas.

A geometria coincide com a configuração de canal/cilindro do
[benchmark DFG Re=20](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html).
Entretanto, a saída desse benchmark é do-nothing; não se deve impor os seus
intervalos como critério exato para a saída p=0/zeroGradient sem estudar a
sensibilidade. As sondas de pressão deste projeto ficam em xc±0,6D, não nos
pontos exatos da superfície usados em algumas tabelas de referência.

## CFD real executado e gerenciamento seguro

Foi encontrada e ativada a instalação nativa **OpenFOAM v2606** em
`/Applications/OpenFOAM-v2606.app`, com wrapper `/opt/homebrew/bin/openfoam`.
Gmsh, gmshToFoam, checkMesh, simpleFoam, pimpleFoam e postProcess foram utilizados.
Não foi preciso instalar Docker ou ferramentas do sistema.

O runner distingue caso ausente, preparado, parcial, falho, numericamente
convergido sem revisão física e aprovado. Cada caso tem `campaign.json`, com
fingerprint de configuração/geração, hashes de entradas/malha e estágios concluídos.
Há lock por caso, preservação de logs anteriores e recusa de reuso quando as
entradas mudaram. Casos antigos sem manifesto não são adotados silenciosamente.
As falhas são registradas e os demais Re continuam.

A retomada usa o último tempo com U e p quando o orçamento ainda não foi
esgotado. Se já atingiu o limite, o runner recusa uma execução vazia que apagaria
um log útil; uma extensão exige configuração e raiz de casos novas. Casos
convergidos válidos não são resolvidos novamente. Um conflito entre libiconv do
OpenFOAM e Gmsh/Homebrew foi corrigido isolando variáveis DYLD apenas no subprocesso
Gmsh, sem alterar bibliotecas do sistema.

Os 14 casos estacionários foram criados e executados. Os 11 casos de Re=10 até
40 atingiram a tolerância 1e-9 dos resíduos externos do SIMPLE. Re=45,48,50 chegaram
a 8.000 iterações sem atingir essa tolerância. Seus campos são diagnósticos,
**não referências estacionárias aprovadas**.

A tabela completa por Re, incluindo resíduos, Cd/Cl, fluxo e pressão, fica em
`results/cfd_validation/cases.csv`; os detalhes e hashes estão em `cases.json`.
Os resíduos usados para aprovação são os primeiros solves de cada iteração
externa, não apenas o último solve linear de pressão.

## Malha

Foi acrescentada uma caixa comum de refinamento da esteira (até xc+10D,
|y-yc|≤D), com tamanho-alvo 0,008 m, mantendo o O-grid junto ao cilindro.
A mesma malha-base foi usada em todos os Reynolds: **13.878 células**,
checkMesh aprovado, não ortogonalidade máxima ~43,35° e skewness máxima ~0,769.
O fluxo discreto de entrada difere do integral analítico por ~0,1134%; isso é
registrado separadamente do desbalanço entrada/saída.

O estudo inicial usou três resoluções com fatores 1,25 / 1 / 0,8:
8.832 / 13.878 / 21.408 células. Foram executados Re=10,30,50.

| Re | Diferença Cd base/fina | Diferença pressão | RMS da diferença u/U na esteira | Estado |
|---|---:|---:|---:|---|
| 10 | 0,0389% | 0,0950% | 0,00113 | Triagem de resolução aprovada |
| 30 | 0,0129% | 0,0847% | 0,00205 | Triagem de resolução aprovada |
| 50 | — | — | — | SIMPLE não convergiu nas três resoluções |

Também é controlada a diferença absoluta de Cl, pois Cl pequeno torna uma razão
relativa pouco informativa. Limites registrados: 2% para Cd/pressão, 0,005 para
Cl e 0,02 para RMS de u/U. São tolerâncias iniciais de engenharia, não intervalos
de literatura nem prova de regime assintótico/GCI. A sequência grossa/base/fina
é preservada para revisão, sem inferir uma ordem de convergência de diferenças
não monotônicas.

## Estabilidade perto de Re=50

Não foi transplantado o limiar de cilindro não confinado. Aqui D/H≈0,244,
a entrada é parabólica e o cilindro é levemente excêntrico. O estudo de
[Sahin e Owens](https://research.itu.edu.tr/en/publications/a-numerical-investigation-of-wall-effects-up-to-high-blockage-rat/)
mostra a dependência das bifurcações com o confinamento. Isso fundamenta investigar
estabilidade nesta geometria, sem fornecer um limiar universal para estes casos.

O [controle de resíduos SIMPLE](https://doc.openfoam.com/2212/tools/processing/numerics/solvers/case-termination/)
é um critério numérico de parada, distinto de estabilidade temporal física.
Oscilações entre iterações do SIMPLE não devem ser chamadas de séries temporais.

Os diagnósticos transientes partem dos campos reais com uma pequena perturbação
local de streamfunction na esteira, com amplitude 1e-3. O caminho atual preserva
o esquema espacial do estado estacionário. O horizonte inicial de 40 s equivale
a 80 U t/D; a aprovação automática conservadora exige fonte estacionária convergida,
decadência do desvio de velocidade e forças quietas na cauda. Mesmo um resultado
positivo é evidência de horizonte finito, não prova por autovalores ou estudo de
passo temporal.

Uma primeira série em `cases/stability/` usou o default transiente limitado do
gerador. Ela foi preservada como diagnóstico exploratório e não é usada para
aprovação de estabilidade. A implementação consolidada e os controles em
`cases/stability_consistent/` preservam `grad(U)` da fonte. Casos não convergidos,
incluindo Re=50, nunca passam a válidos apenas por terminar o transiente.

Se as soluções de Re=48/50 forem instáveis, a formulação estacionária não deve ser
ajustada a um snapshot instantâneo. As opções para a próxima etapa são estudar
a ramificação estacionária instável com análise própria ou formular uma PINN
transiente com entrada temporal. A média temporal também não satisfaz, em geral,
a mesma PDE estacionária sem termos de flutuação. A configuração [10,50] foi
mantida para investigação, sem declarar seus extremos aprovados.

## Exportação e referências

A exportação recusa ausência de revisão física ou hashes desatualizados. Ela
verifica U,p,C,V, dimensões de pressão cinemática, volumes positivos, arrays
finitos, Reynolds e centros fora do sólido. Não preenche campos ausentes com zero.
O NPZ mantém `x[N,3]`, `y[N,3]`, `vol[N]`, `re` e acrescenta proveniência JSON
mais SHA256 externo. A proveniência inclui geometria, fontes e revisão física.

`data.require_approved: true` é padrão clássico: referências sem proveniência
aprovada ou de outra geometria/velocidade são recusadas antes de treinar.
Fixtures artificiais existem somente nos testes unitários e explicitamente
não constituem referências CFD nem validação física.

A revisão automática é conservadora: exige estudo de malha correspondente ao
caso e evidência temporal correspondente. Os demais Re podem exigir revisão e
extensão do estudo; nenhum arquivo é aprovado por interpolar um status de outro Re.
A campanha completa supervisionada permanece bloqueada enquanto não houver os
cinco Re de treinamento e quatro de validação aprovados, particularmente Re=45/50.

## Ablações implementadas por configuração

Os 37 YAMLs em `configs/ablations/` variam um fator por vez em torno da base;
não são o produto cartesiano de largura×profundidade×ativação×loss×dados.

| Grupo | Variantes |
|---|---|
| Normalização | A0 minmax atual; A1 centrada em diâmetro; A2 centrada em altura |
| Loss | B0 original; B1 BC com pesos 1; B2 EMA inversa das normas de gradiente |
| Amostragem | C0 fixa; C1 reamostra/200; C2 50% uniforme+25% anular+25% esteira; C3 substituição residual adaptativa; C4 Re contínuo |
| Arquitetura | Base 64×3 Tanh; larguras 32/128; profundidades 2/4; SiLU/Sine/GELU/Softplus/Sigmoid/Mish |
| Otimização | Adam LR=1e-3/1e-4/3e-4; AdamW decay=1e-4; sem scheduler; Adam+cosseno seguido de L-BFGS opcional |
| Scheduler | Constante, cosseno, degraus e exponencial; decaimentos com o mesmo LR inicial/final |
| Dados | D0=0; D1=64; D2=256; D3=1024; D4=4096 pontos por Re de treino |

A0 já tem escala adimensional de saídas e resíduos; não é uma formulação crua
em SI. A1/A2 mudam somente o condicionamento das entradas, com regra da cadeia
verificada. Sine usa a inicialização linear comum; não é uma nova arquitetura SIREN.

B2 é uma variante controlada inspirada em balanço de gradientes, com EMA=0,9,
fatores limitados a [0,1;10] e atualização/100; não é uma reprodução literal de
um algoritmo publicado. Todos os pesos efetivos são registrados por termo.

C3 mantém o número de pontos ativos: metade explora uniformemente e metade usa
maiores resíduos em um conjunto candidato 4× maior. É substituição residual,
não RAR com crescimento ilimitado. Registra-se separadamente o custo em candidatos.
L-BFGS registra cada avaliação da closure; avaliações da loss, candidatos, tempo e
orçamento de refinamento permitem identificar custo extra, além dos passos Adam.
Se o refinamento for interrompido, a retomada parte do último checkpoint Adam;
não há promessa de continuar o histórico interno de L-BFGS.

As perdas supervisionadas são médias por componente, portanto duplicar a mesma
amostra não aumenta seu peso. Foi testado que não há leitura de Re reservados.
O default inicial passou a usar 2.500 passos e reamostragem a cada 200 passos; C0 define explicitamente pontos fixos. O conjunto de colocação depende da seed de amostragem, permitindo comparação
pareada posterior com as redes híbridas. Estados de amostragem adaptativa e
balanceamento são salvos para retomada reprodutível.

## Justificativa e fases

[Wang, Teng e Perdikaris](https://arxiv.org/abs/2001.04536) motivam medir gradientes
e investigar o desequilíbrio entre termos. O trabalho não garante que o balanceamento
será superior neste escoamento. [Wu et al.](https://arxiv.org/abs/2207.10289) motivam
a comparação controlada de pontos fixos, reamostragem e seleção por resíduos.
O [Expert’s Guide](https://arxiv.org/abs/2308.08468) fundamenta ablações separadas
de condicionamento/otimização e baselines reproduzíveis. A viabilidade de inferência
de campos com restrições Navier–Stokes e dados é ilustrada por
[Raissi, Yazdani e Karniadakis](https://doi.org/10.1126/science.aaw4741);
seu problema de assimilação não substitui a validação desta PINN parametrizada.

1. Infraestrutura: CFD, revisão física, exportação e smokes.
2. Triagem: 2.500 passos por execução, seeds 42,43,44, em todas as variantes; três inicializações por metodologia.
3. Confirmação: variantes selecionadas, 10.000 passos e seeds 42–46. Comparar
   estatísticas de validação e custo; não escolher a seed mais afortunada.
4. Final: protocolo escolhido e orçamento suficiente, `stage: final` no YAML.
   Congelar modelos/configurações antes do teste reservado. Se estender o orçamento,
   criar novo experimento, preservando o anterior e a coerência do scheduler.

A escolha de configurações só usa os quatro Re de validação aprovados.
O score de checkpoint é a média sobre Re da média das três MSE volumétricas
em u/U, v/U e pressão/U² com gauge alinhado. A ponderação igual é definida
explicitamente no espaço adimensional. Erros L2 relativos, NRMSE por variável,
esteira, massa, resíduos e BC ficam separados; training loss não define um vencedor.
Um modelo com problemas nesses controles deve ser rejeitado na revisão final.

## Resultados de software e piloto

Suíte com acesso real ao Metal: **99 passed, 20 skipped** (CUDA ausente).
Inclui derivadas, backward/otimizador, cadeia das normalizações, isolamento dos Re,
peso médio da supervisão, fingerprints, orçamento CFD e retomada das estratégias.
CPU e MPS funcionaram; CUDA não foi testada neste computador.

Os 25 smokes physics-only terminaram em MPS. D1–D4 foram bloqueados pela ausência
de referências aprovadas; não foram convertidos silenciosamente em D0. O teste
unitário de supervisão usa fixtures explicitamente artificiais somente para
verificar o código, não para alegar melhora física com dados.

Piloto paramétrico real de software: 300 passos, 4.096 pontos internos, BC
128/128/256/256, MLP 64×3, Tanh, Adam+cosseno, MPS float32, seed 42,
8.771 parâmetros. Loss 0,6236 → **0,1457833**, 300 avaliações principais,
**6,59 s** registrados (~0,022 s/passo). O tempo do artefato inicial inclui os
diagnósticos finais; o código consolidado separa otimização e análise.
Havia processos CFD concorrentes; isso não é um benchmark isolado de hardware.
O valor de memória do artefato inicial é alocação final MPS, não pico; a versão
consolidada nomeia essas grandezas separadamente e só reporta pico quando disponível.

Nenhuma configuração foi escolhida como vencedora. A pedido do usuário, os 25 casos physics-only foram estendidos para 2.500 passos cada; D1–D4 permanecem bloqueados por dados ausentes. Essa campanha é identificada como `stage: pilot`, sem seleção por CFD. A triagem formal requer `require_cfd: true`. Nenhum teste reservado da PINN foi consultado.
A obtenção de todos os campos estacionários aprovados em [10,50] é uma limitação
científica remanescente, não um requisito contornado com dados fabricados.

## Comandos principais

Execute a partir da raiz do projeto. Para CFD neste Mac, use o wrapper nativo:

```bash
/opt/homebrew/bin/openfoam /Users/cesar/Research/hybrid_cfd/.venv/bin/python run_cfd.py --config configs/campaigns/cfd.yaml
/opt/homebrew/bin/openfoam /Users/cesar/Research/hybrid_cfd/.venv/bin/python run_cfd.py --config configs/campaigns/cfd_mesh.yaml
/opt/homebrew/bin/openfoam /Users/cesar/Research/hybrid_cfd/.venv/bin/python run_cfd.py --config configs/campaigns/cfd_stability.yaml
/opt/homebrew/bin/openfoam /Users/cesar/Research/hybrid_cfd/.venv/bin/python run_cfd.py --config configs/campaigns/cfd_audit.yaml
```

O wrapper pode exigir o caminho absoluto do Python no seu ambiente. Nesta máquina,
foi usado `/Users/cesar/Research/hybrid_cfd/.venv/bin/python`. Em Linux/HPC com o
ambiente OpenFOAM ativo, basta `.venv/bin/python` sem wrapper.

Aprovar somente quando as evidências exigidas passarem; exportar/verificar:

```bash
.venv/bin/python run_cfd.py --config configs/campaigns/cfd_approve.yaml
.venv/bin/python run_cfd.py --config configs/campaigns/cfd_export.yaml
.venv/bin/python run_cfd.py --config configs/campaigns/cfd_references.yaml
```

Esses comandos retornam erro com motivo por Re se a revisão/referência estiver
incompleta; não significam que todos os Re atuais já estejam aprovados.

Treino individual physics-only e physics+data, sem outro executável:

```bash
.venv/bin/python run_classical.py --mode parametric --device mps --steps 2500 --require-cfd --output results/classical_ablations/manual_d0
.venv/bin/python run_classical.py --mode parametric --device mps --steps 2500 --extra configs/ablations/data/D1_64.yaml --require-cfd --output results/classical_ablations/manual_d1
```

Cada grupo pelo mesmo runner, com orçamento/seed/retomada no YAML `pinn.yaml`. O arquivo atual executa pilotos de 2.500 passos sem exigir CFD de validação (`require_cfd: false`), mas mantém a exigência de proveniência para qualquer dado supervisionado. Para triagem com seleção, use `require_cfd: true` e `stage: screening`:

```bash
.venv/bin/python run_classical.py --config configs/campaigns/pinn.yaml --group normalization --dry-run
.venv/bin/python run_classical.py --config configs/campaigns/pinn.yaml --group normalization
.venv/bin/python run_classical.py --config configs/campaigns/pinn.yaml --group loss
.venv/bin/python run_classical.py --config configs/campaigns/pinn.yaml --group sampling
.venv/bin/python run_classical.py --config configs/campaigns/pinn.yaml --group architecture
.venv/bin/python run_classical.py --config configs/campaigns/pinn.yaml --group optimizer
.venv/bin/python run_classical.py --config configs/campaigns/pinn.yaml --group data
```

`--group data` contém D0 e D1–D4 sob protocolo fixo. Não execute todos os grupos de
uma vez para selecionar hiperparâmetros; use a ordem do protocolo. Para confirmação,
defina `variants` no YAML com os nomes escolhidos, `steps: 10000` e
`seeds: [42,43,44,45,46]`. Para CUDA, mude `device: cuda` na mesma configuração.
A identidade de pasta inclui hash de todos os fatores efetivos, seed e orçamento.
Retomada exige configuração e referências idênticas; uma run concluída compatível
é reconhecida. Não há reuso de pasta sob configuração diferente.

Smokes, tabelas e gráficos:

```bash
.venv/bin/python run_classical.py --config configs/campaigns/pinn_smoke.yaml
.venv/bin/python run_classical.py --config configs/campaigns/pinn_analyze.yaml
.venv/bin/python -m pytest -q
```

Antes do teste final, preencha `campaign.runs` em `pinn_selection.yaml` com os
caminhos efetivamente selecionados, após a análise de validação. A lista vazia
é recusada porque nenhum vencedor foi escolhido automaticamente:

```bash
.venv/bin/python run_classical.py --config configs/campaigns/pinn_selection.yaml
.venv/bin/python run_classical.py --config configs/campaigns/pinn_final_test.yaml
```

No segundo YAML, use os mesmos `runs` e manifesto de seleção. A seleção congela
hashes de pesos/configurações sem abrir os campos de teste. O teste verifica as
referências, registra seus hashes pela primeira vez e cria um marcador exclusivo
de início; não permite reaplicar o teste ao mesmo modelo. Uma execução que falhar
após abrir o teste exige auditoria do marcador antes de qualquer decisão posterior.

## Arquivos de saída

- `cases/campaign_report.json`, `cases/*/resumo.json`, `log.*`, `campaign.json`.
- `cases/mesh_study/mesh_study.json` e relatórios transientes nas respectivas raízes.
- `results/cfd_validation/cases.csv` e `cases.json`, uma linha por Reynolds.
- `data/cfd/re*.npz` e `.npz.sha256` somente quando aprovados.
- Por treino: configuração, histórico de todos os termos/pesos, checkpoint Adam,
  initial/final e best quando houver validação; histórico de validação e refinamento.
- `results/classical_ablations/analysis/tables/summary.csv`, `summary_by_re.csv`,
  `summary_seed_stats.csv` e `execution_plan.csv`; figuras PNG/PDF e `figure_manifest.json` em `analysis/figures/`.

As figuras separam orçamentos, amostragens ativas, fases, dispositivos, dtypes e
refinamento L-BFGS. Curvas de validação, erros por Re/variável, custo versus precisão
e boxplots só são produzidos quando existem métricas CFD; ausência não vira zero.
Não há figura de ganho physics+data sem esses experimentos. Estatísticas de seeds
usam média, mediana e desvio-padrão amostral; com uma seed, dispersão fica ausente.

## Organização da campanha de 2.500 passos

Os resultados atuais ficam em `results/classical_ablations/pilots2500/<grupo>/<variante>/s42_<hash>/`. Configuração, histórico, checkpoint e métricas permanecem juntos por execução. O plano completo está em `analysis/tables/execution_plan.csv`. Os casos CFD brutos ficam em `cases/`; os relatórios físicos consolidados em `results/cfd_validation/`; somente NPZ aprovados vão para `data/cfd/`. Pastas e resultados anteriores foram preservados.

## Ampliação de ativações e schedulers

A campanha agora contém 33 configurações physics-only de 2.500 passos e quatro supervisionadas que aguardam CFD aprovado. Ativações: Tanh, SiLU, Sine, GELU, Softplus, Sigmoid e Mish. O grupo `scheduler` compara LR constante, CosineAnnealing, StepLR e ExponentialLR. Os três decaimentos compartilham LR inicial 1e-3, LR final 1e-5 e orçamento de 2.500 passos. O scheduler constante mantém 1e-3. Todos os demais fatores permanecem fixos nessa comparação.

A ampliação passou por 55 testes focados, incluindo backward da PDE nas novas ativações em CPU/MPS e consistência de retomada dos schedulers. Para executar só esse grupo: `python run_classical.py --config configs/campaigns/pinn.yaml --group scheduler`. O notebook continua sendo atualizado apenas ao concluir cada treino.

## Três seeds por metodologia

A campanha `configs/campaigns/pinn.yaml` usa seeds **42,43,44** e 2.500 passos por seed. As 37 variantes correspondem a 111 execuções: 99 physics-only e 12 supervisionadas condicionadas a CFD aprovado. Os resultados da seed 42 são preservados e reutilizados. Pastas, blocos do notebook e gráficos identificam cada seed. A confirmação posterior com cinco seeds continua sendo uma fase separada.
