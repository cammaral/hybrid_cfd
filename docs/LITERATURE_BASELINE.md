# Baseline clássica v2 — 9 de dezembro de 2026

## Decisão e histórico

O default de `configs/classical.yaml` passa a ser uma adaptação da arquitetura
paramétrica de Naderibeni et al. A hipótese é que capacidade e orçamento maiores
possam melhorar a otimização; isso ainda não demonstra que a massa será conservada.
Os 99 pilotos anteriores continuam associados a
`configs/history/classical_pilot2500_v1.yaml`, cópia exata do default anterior.
O gerador de ablações mantém essa base por padrão, preservando hashes e retomada.
O runner individual usa o novo default; a campanha histórica `pinn.yaml` continua v1.
Não há alteração das equações, contornos, supervisão ou dados dos pilotos.

## O que os artigos realmente especificam

| Fonte | Configuração documentada | Diferença para nosso problema |
|---|---|---|
| [Naderibeni et al., 2024, §3](https://arxiv.org/html/2402.03153v1) | 7 camadas ocultas × 100 neurônios; mapa Fourier de 50 bins; Adam, LR 1e-3, 30 mil épocas; 800 mil pontos residuais e 500 mil rotulados (400 mil CFD + 100 mil iniciais/contornos) | Cilindro 2D transiente, Re 100–500, contornos superior/inferior periódicos; inclui supervisão. Não especifica um scheduler nesse trecho. |
| [Sedykh et al., 2024, §§3.2–3.5](https://arxiv.org/html/2304.11247v3) | Tubo: 5 camadas × 128, SiLU, 25 mil pontos, 20 mil iterações L-BFGS. Misturador Y: 5 × 64, SiLU, 1.000 épocas Adam + 100 L-BFGS | Escoamento interno 3D; não é cilindro como obstáculo. O próprio artigo relata falha de propagação e vazão no misturador. Não adotar essa falha como referência de sucesso. |
| [Rao, Sun e Liu, 2020](https://arxiv.org/html/2002.10558v1), preprint §3.1 | 7 camadas de 40 nós; 50 mil pontos LHS refinados perto do cilindro; L-BFGS; saídas função de corrente e tensões | Formulação mista diferente das nossas saídas u,v,p. A continuidade é satisfeita pela função de corrente. A edição publicada mostra comparações 8×40; contagem de camadas deve ser conferida na versão usada. |
| [Chen et al., online em novembro de 2026](https://doi.org/10.1016/j.neunet.2026.109958) | Resumo confirma circuito com reuploading entre redes clássicas e reconstrução do cilindro com 1% dos dados | Não extraímos arquitetura completa e parâmetros do treinamento do texto integral. Não inventar defaults a partir do resumo. |
| [Trahan et al., 2024](https://www.mdpi.com/1099-4300/26/8/649) | Estuda redes clássicas, quânticas e híbridas; caso híbrido em Burgers 2D | Não fornece uma configuração validada para nosso canal com cilindro. |

## Default adotado e adaptações explícitas

| Parâmetro | v1, pilotos | v2, novo default | Origem |
|---|---|---|---|
| Camadas ocultas × largura | 3 × 64 | 7 × 100 | Naderibeni, §3 |
| Ativação | Tanh | Tanh | Mantida do projeto; não atribuída ao artigo |
| Otimizador / LR | Adam / 1e-3 | Adam / 1e-3 | Compatível com Naderibeni |
| Passos Adam | 2.500 | 30.000 | Orçamento nominal de Naderibeni; época e passo não têm custo idêntico entre implementações |
| Scheduler | cosine, até 1e-5 | nenhum, LR constante | Decisão nossa: artigo consultado informa LR, sem prescrever scheduler |
| Pontos interiores por bundle | 4.096 | 8.192 | Adaptação à memória local; **não** são os 800 mil do artigo |
| Reamostragem | cada 200 passos | cada 200 passos | Mantida do projeto; não reproduz o dataset do artigo |
| Pontos por contorno | 128 entrada/saída; 256 paredes/cilindro | mesmos valores | Mantidos para evitar mudar simultaneamente a restrição de contorno |
| Pesos da loss | PDE/continuidade 1; contornos 0,5 | mesmos valores | Mantidos do projeto; não atribuídos ao artigo |
| Dados CFD no treinamento | zero | zero nesta primeira etapa | Diagnóstico disponível; não reproduz a PINN supervisionada do artigo |
| Fourier features | ausentes | ausentes | Adição arquitetural fica para comparação separada |
| L-BFGS | desabilitado | desabilitado | Não misturar otimização de outro artigo no primeiro controle |
| Física / geometria / splits | canal estacionário, Re 10–50 | mesmos | Mantidos do projeto |
| Seeds | 42, 43, 44 | 42, 43, 44 | Mantidas para comparação |

Portanto, **baseline inspirada na literatura, não reprodução integral**. O default
não implementa função de corrente, tensões mistas ou imposição exata de contornos.
O artigo paramétrico usa dados CFD; testar somente a versão sem dados não permite
refutar os resultados publicados.

## Executar pelo runner existente

Planejar as três seeds sem treinar:

```sh
.venv/bin/python run_classical.py --config configs/campaigns/pinn_literature.yaml --dry-run
```

Teste de software curto, em saída separada (não valida a física):

```sh
.venv/bin/python run_classical.py --smoke --device cpu --output /tmp/hybrid_cfd_literature_smoke
```

Executar 30 mil passos para cada seed no MPS:

```sh
.venv/bin/python run_classical.py --config configs/campaigns/pinn_literature.yaml
```

O YAML pede MPS explicitamente, sem fallback silencioso. Se for usar outro backend,
trocar também `output_root` para não misturar protocolos. O notebook recebe uma
seção por conclusão; não precisa ficar executando. Checkpoints antigos não são
continuação válida da nova arquitetura; a nova campanha usa outra pasta.

## Próximas comparações, uma alteração por vez

1. Medir a nova baseline nas três seeds; observar curvas, continuidade, erros dos
   contornos e balanço de vazão, incluindo vazão individual de entrada e saída.
2. Com referências CFD aprovadas de treino e validação, comparar zero versus 1.024
   pontos supervisionados por Reynolds de treino. Criar uma configuração derivada
   com `data.count_per_re: 1024` e `campaign.require_cfd: true`; não usar validação
   como supervisão e não abrir Reynolds de teste.
3. Comparar a inclusão de L-BFGS sobre o mesmo orçamento Adam, com lote fixo no
   refinamento e custo em avaliações de loss reportado separadamente.
4. Se o fluxo continuar inadequado, avaliar restrição integral de massa e, depois,
   formulação por função de corrente. Essas mudanças exigem implementação e
   verificação próprias; ainda não estão habilitadas por este default.

Não selecionar vencedora pela training loss. Mesmo com resíduo local pequeno,
conferir balanço global, perfis de velocidade, pressão com gauge alinhado, forças
e erro CFD nas referências aprovadas. Os 12 treinos supervisionados antigos e a
confirmação automática permanecem bloqueados até haver referências aprovadas.
