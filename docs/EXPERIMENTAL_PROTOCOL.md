# Protocolo experimental proposto

## Hipóteses (não resultados)

- H1: o scrambling inicial (operator size de V†ZV) está associado à loss de
  treinamento da HQPINN Frozen sob budget e arquitetura clássica fixos.
- H2: a associação é semelhante ou diferente na HQPINN Trainable.
- H3: o ganho pareado Trainable–Frozen depende do scrambling inicial.
- H4: a mudança de scrambling após treinar está associada à mudança de loss
  e, mais importantemente, aos erros nos campos u/v/p em Reynolds não usados
  para rótulos supervisionados.

## Comparabilidade

- Identidade de gates: RX input, Rot(phi,theta,omega), CNOT; cada camada usa
  N CNOTs e 3N parâmetros variacionais. `original` = BSE;
  demais padrões alteram somente os alvos CNOT.
- Idênticos n_qubits, n_layers, readout e arquitetura clássica dentro de cada
  bloco de comparação. Varie n_layers de forma estratificada, nunca junte sem
  ajustar o efeito da profundidade.
- Frozen vs Trainable pareados por arquitetura e seed; não concluir que o
  efeito de treinar o QNN seja causado pelo scrambling, pois os parâmetros
  treináveis adicionais também mudam a otimização.
- Quantidade de amostras de PDE/BC, pesos da loss e cosine scheduler fixos.
- Compare performance por mesmas épocas/pontos e também wall-clock.
- `train_discrete` usa Re=10,20,30,40 na PDE; CFD de validação em 15,25,35.
- Média de 3 seeds por padrão para correlação, com 6 padrões por profundidade;
  isso é **evidência exploratória** com n pequeno, não estatística confirmatória.
- Métrica primária de aproximação física: NRMSE e L2 ponderado por volume;
  também registrar resíduos e diferenças de pressão alinhadas por gauge.

## Dados CFD

Pressão OpenFOAM incompressível: `p = physical_pressure / rho`, correspondendo
à aceleração `grad(p)` na PDE. Erros relativos de v (pequena amplitude) podem
parecer elevados; usar também NRMSE em unidades características U e U².
Numerical convergence != validação física. Validar perfil de entrada,
balanço de vazão e arrasto/sustentação (quando disponíveis) antes da publicação.

## Poder estatístico

A correlação Pearson/Spearman entre 6 padrões tem baixo poder; relatar n,
p-value, intervalos e análise de sensibilidade. A replicação por seed estima
dispersão, mas não gera 18 padrões independentes. Usar teste independente
na qualidade física. Evitar frases como "scrambling causa vantagem quântica".
