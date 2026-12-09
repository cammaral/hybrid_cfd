# Continuidade — LEIA PRIMEIRO
Atualizado: 2026-12-09. Resumo operacional; substitui releitura do chat.

## Pedido e modo de trabalho
- Usuário: César. Português, respostas curtas, economizar tokens/créditos.
- Mudanças mínimas; runners existentes + YAML. Não criar runners por experimento.
- Preservar resultados/checkpoints/configs anteriores. Sem Git push automático.
- Atualizar ESTE arquivo quando houver resultado, decisão ou job novo; substituir
  estado desatualizado, sem acumular transcrição. Manter pequeno (~1–2 mil tokens).
- MPS float32 explícito no Mac; sem fallback silencioso. GPU requer execução fora
  do sandbox. Evitar duplicar jobs; consultar seus `_campaign/job.json` e logs finais.
- Não lançar próxima fase sem pedido. Última decisão: encerrar antecipadamente os dois
  controles sem dados após a comparação parcial aos2500 passos. Encerrados.

## Objetivo/física
PINN clássica confiável para canal com cilindro, depois comparação com híbrida
clássico–quântica (scrambling). NS 2D incompressível estacionária, Re=10–50.
L=2,2; H=0,41; D=0,1; centro=(0,2;0,2); U_médio=0,2; rho=1 (SI).
Entrada parabólica; sólidos no-slip; saída p=0 e du/dx=dv/dx=0 penalizados.
Pressão cinemática P/rho; nu=UD/Re. Rede (x,y,Re)->(u,v,p).
Autograd em coordenadas físicas, normalização dentro do grafo.
Resíduos escalados por U²/D (momento), U/D (continuidade).

## Implementação
- `run_cfd.py`: campanhas CFD por YAML; `run_classical.py`: PINN clássica.
- `run.py`: protótipo híbrido preservado, ainda NÃO pareado ao pipeline clássico.
- `configs/classical.yaml`: default 7×100 Tanh, Adam 1e-3 constante, 30k passos,
  8192 interiores, entrada/saída128, paredes/cilindro256, reamostrar200.
  Pontos são TOTAIS por bundle, divididos entre Re no modo paramétrico.
- Loss: momento/continuidade1; cada contorno0,5; cada dado u/v/p1.
- `model.hard_solid_bc: true` em `method/flow.py`, opcional, default falso,
  compartilhado MLP/HSWAP. Multiplica u,v por:
  `4*y*(H-y)/H² * (r²-R²)/(r²+R²)`. Pressão intacta.
  Zera velocidade sólida até arredondamento; NÃO garante divergência zero.
- 76 testes passaram após essa mudança, incluindo derivadas/backward clássico e
  híbrido; preflight MPS passou. Não equivale a validação física.

## Referência e avaliação
- CFD Re20: convergido numericamente, massa fechada; aprovação completa de malha/
  estabilidade PENDENTE. Re45/50 não convergiram no orçamento anterior.
- Dataset exploratório: `data/cfd_diagnostic_re20/re20.npz`, 13878 células,
  approved=false, diagnostic_only=true; export explícito via YAML
  `configs/campaigns/cfd_export_re20_diagnostic.yaml`.
  Exportação normal continua exigindo aprovação; não aprovar artificialmente.
- Em Re20 fixo: split ESPACIAL 70/10/20%, seed dados2026; 1024 células de TREINO
  supervisionadas. Validação1387 células, seleção por erro CFD; teste NÃO avaliado.
- Métricas ponderadas por volume; pressão alinhada por gauge, L2 p com referência
  centrada. RMSE/U e erro relativo L2 são distintos. v pequeno infla erro relativo.
- Massa: diferença de vazão / UH; fluxo completo inclui paredes e cilindro.
- Re reservados paramétricos: 12,22,32,38,48. Não abrir para seleção.

## Resultados consolidados (todas as contas abaixo concluídas)
Re20, seed42, rede7×100, dados1024, passos10k. Única diferença: hard_solid_bc.
Pesos iniciais idênticos verificados bit a bit.

| Métrica | Soft | Hard |
|---|---:|---:|
| Checkpoint escolhido | 9500 | 9000 |
| L2 relativo u | 0,569% | 0,418% |
| L2 relativo v | 2,929% | 2,366% |
| L2 relativo p | 1,728% | 1,682% |
| Fluxo líquido completo / UH | 1,635% | 0,297% |
| Erro relativo Cd | 0,162% | 0,862% |
| Erro absoluto Cl | 0,03352 | 0,00975 |

Hard melhora campo, esteira e resíduos MÉDIOS, elimina vazamento sólido;
Soft acerta melhor Cd. Alguns máximos locais de resíduos pioram com Hard.
Último passo != selecionado: fluxo completo no passo10k Soft0,494%, Hard0,417%.
Não misturar indicadores de checkpoints diferentes como se fossem uma solução.
Integração divergência/fluxo concordou aproximadamente (Hard0,299%/0,297%).
Resultados plausíveis para PINN supervisionada; 1 seed e CFD exploratório.
Não afirmar superioridade à literatura, generalização ou vantagem quântica.

## Onde continuar (ler só se necessário)
- Configs: `configs/classical_cfd_re20_diagnostic_10k.yaml` (Soft),
  `configs/classical_cfd_re20_hard_solid_10k.yaml` (Hard).
- Runs: `results/classical/cfd_re20_diagnostic_10k/s42` e
  `results/classical/cfd_re20_hard_solid_10k/s42`.
- Consolidação: `results/classical/cfd_re20_comparison/REPORT.md`, `metrics.json`,
  `summary.csv`, `fields.png`, `errors.png`, `training_residuals.png`.
- Notebook: `notebooks/acompanhar_campanha.ipynb`, atualizado por conclusão;
  não deixar loop/timer rodando nem reler notebook inteiro.
- Histórico: 99 pilotos sem dados, 33 variantes×3seeds×2500. Base64×3 teve
  desequilíbrio ~87%. Preservados com `configs/history/classical_pilot2500_v1.yaml`.
  Campanha physics-only 30k em `results/classical_ablations/literature_v2`:
  1/3 concluída (seed42); seeds43/44 sem metrics concluídas nesta checagem.
  Não retomar por suposição; verificar processo/checkpoint antes.

## Controles sem supervisão — ENCERRADOS antecipadamente pelo usuário
- soft: `results/classical/re20_no_data_soft_10k`; checkpoint preservado no passo3000.
- hard: `results/classical/re20_no_data_hard_10k`; checkpoint preservado no passo2500.
- Comparação justa disponível aos2500 passos; encerramento é decisão de triagem,
  não demonstra que os treinos sem dados não melhorariam até10k.
- Configs `configs/classical_re20_no_data_soft_10k.yaml` e
  `configs/classical_re20_no_data_hard_10k.yaml`; ainda especificam10k para eventual
  retomada idêntica com --resume. Não retomar sem pedido.
- Históricos/logs/checkpoints preservados; motivo em `_campaign/stopped_by_user.json`.
- Próximo passo depende da decisão do usuário; não há nova fase autorizada.

## Parcial fatorial aos MESMOS 2500 passos (validação, seed42)
| Treino/contorno | L2 u | L2 v | L2 p |
|---|---:|---:|---:|
| Dados1024/Soft | 1,78% | 9,31% | 3,01% |
| Dados1024/Hard | 2,55% | 32,98% | 3,09% |
| Sem dados/Soft | 63,75% | 48,70% | 102,02% |
| Sem dados/Hard | 25,37% | 21,79% | 46,99% |
Parcial: supervisão ajuda muito; Hard ajuda sem dados; com dados Hard oscila e
estava pior exatamente no2500, apesar de terminar melhor nos checkpoints10k.
Não é comparação de melhores checkpoints; massa não avaliada nesse recorte.

## Literatura: interpretação correta
- Rao2020, arxiv:2002.10558: cilindro, função de corrente+tensões, L-BFGS;
  continuidade estrutural. Não é nossa formulação u,v,p.
- Naderibeni2024, arxiv:2402.03153: 7×100 COM Fourier/dados CFD, transiente;
  nosso default é adaptação parcial, não reprodução.
- Sukumar2022, arxiv:2104.08426: contornos exatos por funções geométricas;
  nossa máscara é construção própria baseada no princípio.
- Sedykh2024, arxiv:2304.11247: híbrida paralela, 3D; 21% de ganho na LOSS,
  também relata falha de fluxo; não garante massa.
- Trahan2024, doi:10.3390/e26080649: híbrida em Burgers1D+tempo, não NS2D.
- Detalhes: `docs/CFD_SUPERVISED_RE20_TEST.md` e
  `docs/REVIEW_PINN_HYBRID_20261209.md`. A revisão externa está no anexo do chat;
  recomenda este mesmo fatorial e validação de diagnósticos.

## Pendência antiga fora da fase atual
Manual didático PDF solicitado anteriormente teve primeira versão gerada, mas
revisão/entrega final ficaram pendentes. Ver `docs/manual/` e `output/pdf/`.
Não declarar PDF finalizado/entregue. Automação antiga de pilotos foi PAUSADA
por ausência de CFD aprovado; não reativar nem confiar no prompt antigo para v2.
