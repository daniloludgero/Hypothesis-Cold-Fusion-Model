# Variante com calibração medida

Resultados recalculados em separado, para comparação. O artigo, `results/` e `paper/` não mudaram.

O que muda na variante (`PDD_CALIBRATION=measured`, ver `src/pdd_model/calibration.py`):

| Entrada | Atual | Medida |
|---|---|---|
| D do deutério a 298 K (m²/s) | 4,18 × 10⁻¹¹ | 4,76 × 10⁻¹¹ (Völkl et al. 1971) |
| D do hidrogênio a 298 K (m²/s) | 3,74 × 10⁻¹¹ | 3,80 × 10⁻¹¹ (Völkl et al. 1971) |
| R/R0 a partir de 0,70 de carga | pontos próprios | curva SRI (McKubre & Tanzella 2006, Fig. 5) |

Os dois conjuntos de dados foram lidos de figuras. A mudança é conjunta: não separamos o efeito de cada uma.

## Afirmações do artigo que deixariam de valer

| Afirmação atual | Com a calibração medida |
|---|---|
| Em d = 0,44, a corrida sem jitter nunca cruza, e o jitter eleva P_cross de 0 até 36,5% | A corrida sem jitter já cruza (100%). Esse ponto deixou de estar abaixo da fronteira: a análise de jitter precisa de novos valores de d |
| O protocolo "de fronteira" cruza em 35,7% das repetições | Cruza em 87% |
| O ótimo determinístico tem o menor percentil 95 de temperatura (72,7 contra 78,7 °C) | Os dois ficam praticamente iguais (72,8 contra 72,6 °C) |
| A regra pareada detecta 0,30 W em nenhuma corrida | Detecta em 16% |
| Sem controle, 0,60 W é detectado em 4% das corridas | Detectado em 84% |
| A previsão vai de 0,11 a 0,29 W conforme a lei de transporte (resumo) | De 0,12 a 0,32 W |
| O modelo concentrado superestima a fonte em quatro vezes | 3,7 vezes |

## Conclusões que se mantêm

- As cinco decisões do teste de falsificação são as mesmas, sem falso positivo nos controles.
- A fronteira móvel continua sem cruzar com f = 1 e cruza mais cedo com o fator termodinâmico.
- O modelo concentrado continua não detectando uma fonte de 0,45 W (4% das corridas, antes 0%).
- Pulsar continua melhor que corrente constante para estimar a passivação.
- O limiar de carga continua sendo o parâmetro de maior influência na potência média.

## Conteúdo

- `COMPARISON.md`: métricas e linhas de tabela que mudaram.
- `results/` e `paper/`: saídas novas, com os mesmos nomes das atuais. Não há PDF, porque o texto do artigo não foi reescrito.

## Reproduzir

```bash
python3 scripts/run_variant.py      # cerca de 20 min em 4 núcleos
python3 scripts/compare_variant.py
```
