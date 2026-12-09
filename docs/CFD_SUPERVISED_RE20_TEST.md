# Teste curto com pontos CFD — Re 20

Configuração: `configs/classical_cfd_re20_diagnostic.yaml`.
Uma seed (42), 2.500 passos Adam, rede Tanh 7×100, LR constante 1e-3,
8.192 pontos interiores e 1.024 células CFD de treinamento. Sem restrição
integral de vazão e sem camada quântica. Treino iniciado em 9 de dezembro de 2026.

O caso `cases/re20_steady` convergiu numericamente e tem balanço de massa fechado.
Sua aprovação de independência de malha/estabilidade ainda está pendente. Por isso
a referência fica em `data/cfd_diagnostic_re20`, com `approved: false` e
`diagnostic_only: true` na proveniência. Ela não é aceita como referência aprovada
pelo pipeline de seleção/validação definitiva. A exportação padrão continua
exigindo aprovação; `diagnostic: true` é uma opção explícita para esse teste.

O modo fixo usa divisão espacial determinística em treino/validação/teste dentro
do Re 20. Os 1.024 pontos vêm somente da parte de treino; a seleção usa a parte de
validação. Reynolds reservados de teste não são carregados. O resultado responde
se a PINN ajusta esse campo numérico; não prova precisão frente ao escoamento real.

Reproduzir a exportação pelo runner existente:

```sh
.venv/bin/python run_cfd.py --config configs/campaigns/cfd_export_re20_diagnostic.yaml
```

Com o dataset já exportado, treinar:

```sh
.venv/bin/python run_classical.py --config configs/classical_cfd_re20_diagnostic.yaml --mode fixed --re 20 --output results/classical/cfd_re20_diagnostic/s42 --require-cfd
```

Para retomar exatamente a mesma configuração, acrescentar `--resume`. Não repetir
o comando enquanto o processo registrado em `_campaign/job.json` estiver ativo.
O lançamento desta sessão acrescenta o resultado ao notebook ao terminar.

Comparar vazão, continuidade, momento e erro nas células de validação espacial.
Não atribuir eventual melhora exclusivamente aos dados comparando com a campanha
paramétrica: esse teste também fixa Re. Um controle sem dados no mesmo Re e
orçamento será necessário para isolar o efeito da supervisão.

## Controle de orçamento: 10.000 passos

Foi iniciado um novo treino, do zero e com a mesma seed 42, usando
`configs/classical_cfd_re20_diagnostic_10k.yaml`. Somente `training.steps` muda
de 2.500 para 10.000; dados, divisão espacial, pesos, arquitetura, amostragem e LR
constante permanecem iguais. Saída: `results/classical/cfd_re20_diagnostic_10k/s42`.
Não é retomada com orçamento alterado do checkpoint antigo. O manifesto em
`_campaign/job.json` registra hashes da configuração e do dataset e o processo.

Ao analisar, distinguir o checkpoint escolhido por validação do checkpoint do
último passo: a seleção pode preferir um passo anterior a 10.000. Conferir fluxo
por cada superfície, fluxo líquido, continuidade, momento e erro nas mesmas
células de validação. Não abrir a divisão espacial de teste.

## Literatura sobre vazamento e conservação — pesquisa de 09/12/2026

| Fonte primária | Tratamento descrito | Relação com este teste |
|---|---|---|
| [Sukumar e Srivastava, CMAME 389 (2022), 114333](https://arxiv.org/abs/2104.08426) | Funções de distância aproximadas e interpolação para impor contornos exatamente. Para Dirichlet homogêneo, a saída é multiplicada por uma função que zera no contorno. | Forma de impedir velocidade nas superfícies sólidas por construção. Artigo geral de PDEs; não alegar demonstração específica do nosso canal. A construção precisa ser suave e compatível com os demais contornos. |
| [Rao, Sun e Liu (2020)](https://arxiv.org/html/2002.10558v1) | Função de corrente e tensões mistas para cilindro laminar; continuidade satisfeita pela definição das velocidades. | Trata a divergência estruturalmente. Sozinha não impõe impermeabilidade: a função de corrente também precisa atender aos contornos sólidos. Mudança maior que reponderar a loss. |
| [Fluids 9 (2024), 296, §2](https://www.mdpi.com/2311-5521/9/12/296) | Continuidade integral em dez seções por batch, usando a vazão conhecida da entrada; maior densidade de pontos de não deslizamento perto do obstáculo. | Evidência direta de uso de restrição de vazão em PINN paramétrica. Geometria é degrau, não nosso cilindro. É uma penalização numérica, não igualdade exata. |
| [Wang, Teng e Perdikaris, SISC (2021)](https://doi.org/10.1137/20M1318043) | Balanceamento das contribuições da loss usando estatísticas de gradientes. | Explica por que minimizar a soma pode deixar contornos mal atendidos. Não justifica um peso universal igual a 5 nem garante solução desse caso. |
| [Sedykh et al., MLST (2024), §§II e III](https://arxiv.org/html/2304.11247v3) | Contornos via MSE; rede híbrida e transferência de aprendizado para melhorar treinamento. Relata desaparecimento do fluxo no misturador; ganho híbrido de 21% é na loss. | O “Filter” separa pontos/termos da loss; não é imposição exata de velocidade. Não encontramos nesses trechos um mecanismo que garanta vazão ou impermeabilidade por construção. |
| [Trahan, Loveland e Dent, Entropy (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11353915/) | Termos de condições iniciais/contorno na loss; investigação híbrida limitada a Burgers 2D. | Não demonstra tratamento de vazamento em paredes de Navier–Stokes incompressível. Não transferir conclusões automaticamente para nosso caso. |

Decisão: aguardar a comparação de 2.500 versus 10.000 passos antes de alterar
pesos ou formulação. Se o vazamento persistir, impor exatamente velocidade nula
nas superfícies sólidas é uma alternativa sustentada na literatura; deve ser uma
opção configurável compartilhada pelos modelos clássico e híbrido. Essa condição
elimina vazamento sólido, mas não substitui a continuidade no interior.

## Comparação paralela: sólidos com velocidade zero por construção

Opção `model.hard_solid_bc: true`, desabilitada por padrão. O runner continua
`run_classical.py`. Configuração: `configs/classical_cfd_re20_hard_solid_10k.yaml`.
Usa Re 20 fixo, seed 42, 10.000 passos, a mesma rede, dados, pesos e amostragem
do controle 10k. Somente a transformação das velocidades é habilitada.
Saída: `results/classical/cfd_re20_hard_solid_10k/s42`.

Para coordenadas físicas, definimos

```
w = 4*y*(H-y)/H**2
s = ((x-cx)**2 + (y-cy)**2 - R**2) / ((x-cx)**2 + (y-cy)**2 + R**2)
u = U*w*s*NN_u
v = U*w*s*NN_v
p = U**2*NN_p
```

com R=D/2. As funções são adimensionais, suaves e sem raiz/clamp; zeram as duas
velocidades em y=0, y=H e no círculo, até arredondamento numérico. A pressão
mantém a saída original. Entrada/saída continuam penalizadas como antes.
Isso impõe não deslizamento/impermeabilidade, mas não continuidade exata no
interior nem balanço entrada/saída por construção. A transformação afeta o campo
interno e suas derivadas, que entram integralmente na loss de Navier–Stokes.

A transformação vive em `FlowNet.forward`, compartilhada por MLP e HSWAP.
Não adiciona parâmetros treináveis, preserva os pesos iniciais pareados e não
altera os modelos que não habilitam a opção. Os termos sólidos da loss são
mantidos; com a opção ativa, tornam-se nulos até arredondamento.

Validação: 76 testes de núcleo/pipeline clássico passaram, incluindo igualdade
da pressão para pesos idênticos, velocidade nula em paredes e 64 pontos do
círculo, gradcheck em float64 e backpropagation através de resíduos de segunda
ordem, para MLP e HSWAP. O lançamento também verifica backward no MPS float32.
Esta construção é uma adaptação ao canal, não reprodução integral de uma
formulação de funções de distância publicada.

Ao concluir, comparar os dois testes de 10k nas mesmas células de validação:
erro do campo, fluxos por superfície, balanço completo e resíduos. Reportar o
passo selecionado e a diferença entre checkpoint selecionado e último passo.
