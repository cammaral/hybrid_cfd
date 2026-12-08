# M4 — Normalização espacial

Aplicar sobre a atualização Etapa 1. O ZIP contém apenas `equation/cylinder.py`, `optimize/trainer.py`, `configs/pinn.yaml`, `tests/test_normalization.py` e este README. Preserve eventuais alterações locais (por exemplo, o dispositivo do YAML).

- `model.input_normalization: minmax`: transformação original por comprimento e altura, sem mudança de cálculo ou identidade dos checkpoints anteriores.
- `diameter`: (x-xc)/D, (y-yc)/D.
- `height`: (x-L/2)/H, (y-H/2)/H.

A transformação permanece no grafo de autograd; as coordenadas externas continuam em SI. Escalas de saída, resíduos, tempo, arquitetura, loss, amostragem e CFD não mudam. Novas normalizações têm identidades próprias. A identidade do hardware e a política de reaproveitamento entre varreduras não foram alteradas. Nos notebooks anteriores, filtre `cfg['model'].get('input_normalization','minmax') == 'minmax'` para não misturar M4 com M1–M3.

## Executar somente os dois novos casos (10 treinamentos)

```bash
python run_pinn.py \
  --seeds 42 43 44 45 46 \
  --steps 10000 \
  --resume \
  --sweep 'training.learning_rate=[0.01]' \
  --sweep 'sampling.interior=[4096]' \
  --sweep 'sampling.resample_every=[0]' \
  --sweep 'model.input_normalization=[diameter,height]'
```

Use o dispositivo do YAML ou `--device cpu`, `--device mps` ou `--device cuda`. Reaproveite os cinco resultados anteriores minmax. O comando com `--dry-run` confirmou 10 combinações. Testes de normalização, regra da cadeia, compatibilidade de estado/identidade e retomada em CPU passaram. Foi realizado smoke test de dois passos por nova normalização em CPU, sem referência CFD. Não foram realizados treinos completos nem avaliação contra os campos reais do OpenFOAM, ausentes do ZIP original.
