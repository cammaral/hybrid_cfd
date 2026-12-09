# Revisão científica e de implementação — 9 de dezembro de 2026

## Conclusão

O projeto implementa uma PINN convencional de variáveis primitivas para o canal
com cilindro. Ainda não temos uma baseline fisicamente validada nem comparação
pareada com a rede híbrida. O default v2 é inspirado em parte dos hiperparâmetros
de um artigo, não uma reprodução do método que apresentou bons resultados.
Esta revisão não altera os códigos/configurações carregados pelos treinos ativos.

## Literatura confrontada com a implementação

1. **Naderibeni et al. (2024), §3**, [texto](https://arxiv.org/html/2402.03153v1).
   Usa 7 camadas de 100 neurônios, Fourier features de 50 bins e treinamento com
   dados CFD mais resíduos. Nosso default aproveitou dimensões e orçamento nominal,
   mas não Fourier features nem supervisão. Também mudam regime temporal, Reynolds,
   geometria e contornos. Não é justificável esperar a mesma precisão apenas da MLP.
   Épocas do artigo não equivalem automaticamente aos nossos passos full-batch.
2. **Rao, Sun e Liu (2020), §§2–3**, [preprint](https://arxiv.org/html/2002.10558v1).
   É uma referência próxima de geometria e contornos: entrada parabólica, paredes
   e cilindro sem deslizamento. O ingrediente decisivo diferente é a formulação com
   função de corrente e tensões, continuidade estruturalmente satisfeita e L-BFGS.
   Nossa rede retorna u,v,p e usa continuidade como penalização. Copiar camadas não
   transfere essas propriedades. O preprint descreve 7 camadas de 40 nós no caso
   estacionário; a contagem deve ser vinculada à versão do artigo.
3. **Sedykh et al. (2024), §§III.0.2–III.2**, [texto](https://arxiv.org/html/2304.11247v3).
   O caso com bons erros quantitativos é um tubo 3D comparado a OpenFOAM. A rede
   híbrida usa caminhos clássico e quântico em paralelo; nosso HSWAP usa um caminho
   sequencial clássico → circuito → saída linear. O ganho de 21% é na loss no
   experimento híbrido. Os próprios autores mostram falha de propagação do fluxo
   no misturador. Não é evidência de que a arquitetura resolve nosso balanço de massa.
4. **Trahan, Loveland e Dent (2024)**,
   [texto](https://pmc.ncbi.nlm.nih.gov/articles/PMC11353915/).
   Fundamenta redes com componentes clássicos e quânticos, mas a investigação
   híbrida é limitada a Burgers 2D. Não valida escoamento incompressível em nosso
   canal. Resultados de simulador e economia de parâmetros não demonstram vantagem
   de tempo ou vantagem quântica em hardware.

## Achados por prioridade

| Prioridade | Achado | Evidência / consequência |
|---|---|---|
| Alta | Conservação de massa ainda inadequada | Seed 42 v2: desequilíbrio médio de entrada/saída de 31,1% nos Re de validação; antes 86,4%. Nenhum dos dois campos está aprovado. |
| Alta | Nenhuma referência CFD exportada | `data/cfd` não contém NPZ. Não há comparação de campos, pressão, esteira ou forças com solução aprovada. |
| Alta | Clássico e híbrido usam protocolos diferentes | `classical/train.py` e `optimize/trainer.py` compartilham loss/resíduo, mas têm sementes de amostragem, checagem de proveniência e seleção de checkpoints diferentes. O híbrido usa configuração 3×64, a nova clássica 7×100. |
| Alta | O protocolo publicado não foi reproduzido | Supervisão/Fourier de Naderibeni e função de corrente/tensões de Rao não estão na baseline. |
| Média | Diagnóstico final original é pequeno | Apenas 256 pontos interiores por Re e 64 por grupo de contorno. Pode ter variância relevante e não fornece convergência da estimativa. |
| Média | Pontos são divididos entre Reynolds | Os 8.192 pontos são totais por bundle, cerca de 1.638 por Re de treino, em média. Entrada/saída têm cerca de 26 pontos por Re cada; paredes/cilindro, cerca de 51 cada. Não são essas quantidades por Re. |
| Média | Loss registrada precede atualização | `history.csv` registra o valor calculado antes de `opt.step()`. `loss_final_step` não é uma reavaliação do checkpoint final, nem do selecionado após eventual L-BFGS. |
| Média | Comparação v1/v2 muda vários fatores | Capacidade, LR/scheduler, número de pontos e orçamento mudam juntos. Há evidência de melhora global, sem atribuição causal a um fator. |
| Média | Estacionariedade ainda exige verificação CFD | Não assumir que todo Re 10–50 é estável apenas pelo valor de Reynolds; geometria confinada e condição de saída afetam o problema. |

## Verificações positivas

- `equation/navier_stokes.py`: termos convectivos, pressão cinemática, viscosidade
  `nu=U_mean*D/Re` e escala dos resíduos são coerentes com Navier–Stokes estacionário
  2D. Derivadas em Re não entram indevidamente nas equações espaciais.
- `method/flow.py`: normalização dentro do grafo; a diferenciação automática
  incorpora a regra da cadeia. Velocidades e pressão têm escalas físicas explícitas.
- `optimize/losses.py`: entrada parabólica e não deslizamento; saída com pressão
  zero e gradiente longitudinal de velocidades. São penalizações suaves, não
  condições impostas exatamente.
- CFD e PINN compartilham entrada parabólica e condições físicas principais.
  As condições numéricas de gradiente de pressão em paredes/entrada do OpenFOAM
  não aparecem como penalizações explícitas na PINN; não afirmar identidade de
  todos os operadores de contorno.
- Separação de Reynolds de treino/validação/teste e hashes/configurações dos 99
  pilotos foram preservados. A revisão não abriu campos de Reynolds de teste.
- Há testes de derivadas de segunda ordem e backpropagation no backend quântico.
  Isso verifica software, sem estabelecer precisão física ou vantagem quântica.

## Auditoria adicional da seed 42, sem modificar os treinos

Carregamos apenas `final.pt`/`checkpoint.pt` concluídos em CPU float32, com uma
thread, sem CFD ou dados reservados. Reavaliamos o lote final e usamos uma nova
semente espacial, com 4.096 pontos interiores em cada Re de treino e validação.

- Loss do último log: 0,00135993; reavaliada após atualização no mesmo lote:
  **0,00135201**. A diferença pré/pós-update não explica o problema físico.
- Nos Re de validação, a soma média das três MSEs de PDE nos 4.096 pontos novos
  foi **0,0102704**. Esse valor não inclui contornos e usa outra distribuição de
  Reynolds que o lote final. Não interpretar a razão entre losses como erro CFD
  ou como prova isolada de overfitting.
- Quadratura da vazão com 128, 512 e 2.048 pontos deu praticamente o mesmo
  desequilíbrio. Em Re 15: 51,059% → 51,058%; em Re 45: 18,050% → 18,049%.
  O problema não é explicado por resolução insuficiente dessa integral.
- A métrica entrada/saída é `abs(Qout-Qin)/(U_mean*H)`, não porcentagem de erro
  de velocidade. Fluxo líquido incluindo paredes/cilindro é outra métrica; os
  contornos suaves permitem também pequenas velocidades normais nesses locais.

Resultados completos em
`results/classical_ablations/literature_v2/analysis/seed42_review_audit.json` e
comparação histórica em `seed42_comparison.json`. Não sobrescrevemos métricas
originais com a auditoria.

## Ordem recomendada antes de ampliar a campanha

1. Concluir as três seeds já iniciadas e medir a dispersão dos diagnósticos,
   sem mudar os arquivos de configuração dessas execuções.
2. Estabelecer primeiro um caso fixo em Re 20, com referência CFD aprovada,
   e exigir balanço de massa/contornos/erro de campo aceitáveis antes de tentar
   cobrir toda a faixa paramétrica.
3. Fazer uma comparação controlada sem/com supervisão CFD esparsa no mesmo caso.
   É o ingrediente central disponível por configuração do artigo paramétrico.
4. Se a opção for resolver sem dados, considerar explicitamente a formulação de
   Rao (função de corrente + tensões) como uma alteração científica separada.
   Penalidade integral de vazão é uma intervenção menor possível, mas não
   substitui continuidade local nem resolução de momento.
5. Só comparar híbrida e clássica depois de unificar amostragem, loss, referências,
   orçamento, seleção e avaliação. Usar controle com circuito congelado e controle
   clássico para o gargalo de representação; reportar custo além dos parâmetros.

Não iniciar uma nova busca ampla de arquiteturas ou atribuir ganho ao scrambling
antes desses controles. Esta revisão não modifica o default nem inicia nova fase.
