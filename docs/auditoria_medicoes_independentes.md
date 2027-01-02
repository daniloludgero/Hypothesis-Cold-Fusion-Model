# Verificação dos dados disponíveis para testar as hipóteses

Esta auditoria examina os dados disponíveis no repositório e reproduz uma análise dos registros de aquecedores. Não houve acesso a uma célula de paládio, instrumentos conectados ou novos dados experimentais. Assim, os resultados abaixo não são novas medições de Pd–D e não estabelecem a validade das hipóteses de inserção e recombinação.

## Dados examinados

Os três arquivos em `data/empirical/raw/` são registros de temperatura e comando de aquecedores TCLab. Não contêm eletrólise de Pd–D, medições de gases ou carregamento do paládio. Os dois primeiros coincidem com os hashes registrados em `PROVENANCE.md`. O terceiro tem SHA-256 `bedba40b488a66db3be7508ef35c4e0496b4d2d1280c6de9a93eff77a297b8ac`, mas aquele arquivo de proveniência não informa um hash de referência para comparação. A conferência de hash verifica identidade com uma referência local, sem confirmar, por si só, a origem ou a calibração dos instrumentos.

Os arquivos `template_stage_*.csv` são dados sintéticos. Os arquivos em `results/` contêm saídas do modelo ou análises derivadas, incluindo tabelas históricas inseridas no código. Não são novas séries medidas de Pd–D.

O arquivo `src/pdd_model/benchmarks.py` descreve as pressões de platô como valores consistentes com relações de Van 't Hoff ancoradas em valores de referência. Os pontos de resistência usados como referências também são âncoras da própria interpolação em `thermodynamics.py`. Portanto, a concordância com esses pontos não pode ser tratada como uma validação independente das hipóteses cinéticas ou como uma medida de desempenho fora da calibração. Não foi feita nesta auditoria uma verificação das publicações originais ou da transcrição dos valores.

## Verificação térmica reproduzida

Executei `scripts/run_real_timeseries_audit.py` em uma cópia temporária com os registros locais e o código atual. Os valores dependem das conversões de comando dos aquecedores para potência adotadas no repositório, da calibração térmica e do tratamento de autocorrelação. Elas não foram verificadas com uma medição independente de potência nesta auditoria.

| Ensaio TCLab | Residual integrado médio | Erro padrão efetivo do método | Resultado do código |
|---|---:|---:|---|
| SISO, calibração com aquecimento e resfriamento | −38,65 mW | 78,1 mW | `CONTROL_PASS` |
| MIMO, calibração com aquecimento e resfriamento | −49,69 mW | 38,1 mW | `CONTROL_PASS` |
| SISO longo, calibração somente no aquecimento | +170,16 mW | 18,1 mW | `CONTROL_BIAS_DETECTED` |

Esses são valores calculados a partir de observações físicas já registradas, sujeitos às hipóteses do auditor. Os dois primeiros registros são consistentes com os critérios de controle do código, sem demonstrar ausência exata de erro. O último mostra que uma calibração inadequada pode produzir residual positivo em um aquecedor. Os testes que subtraem 150, 250 ou 350 mW do sinal de entrada reutilizam o mesmo registro e constituem reanálises artificiais, não novas medições independentes.

A variância do ruído passou a ser estimada a partir dos mesmos blocos, em vez de tratada como conhecida. Com 1,68 amostras efetivas, nenhum desses testes é conclusivo, nem o de 350 mW (2 ln B₁₀ = 3,4). A comparação entre seis modelos térmicos (`src/pdd_model/heater_transfer.py`) mostra ainda que, no registro longo, todos deixam um excesso aparente de 80 a 206 mW, mesmo quando a calibração inclui parte do resfriamento.

## O que falta medir nas células Pd–D e Pd–H

| Hipótese ou parâmetro | Dados necessários para uma verificação independente |
|---|---|
| Carga disponível e inserção | Corrente e tempo sincronizados, inventário inicial e variação do conteúdo de H/D no paládio medidos por um método independente, além de massa e geometria do eletrodo. Resistência elétrica pode complementar a medição, mas sua inversão depende de calibração e do perfil radial. |
| Fração de recombinação e hipótese de ausência de estoque de gás | Balanço temporal de H₂/D₂ e O₂, com vazões e composição dos fluxos relevantes, pressão, temperatura, volume do espaço gasoso e teste de vazamento. É necessário incluir acumulação, transporte e eventuais reações laterais para distinguir falta de gás na saída de recombinação interna. |
| Entalpia de sorção e calor convencional | Calorimetria calibrada com controles de aquecimento e resfriamento, corrente e tensão sincronizadas, temperatura da célula e do banho e medição de carregamento. A referência termodinâmica da entalpia deve ser compatível com o balanço adotado. |
| Perdas térmicas e deriva do eletrólito | Controles independentes ao longo da faixa de temperatura e do volume estudados, incluindo massa ou volume do eletrólito, evaporação e incertezas de calibração. |
| Hipótese de fonte adicional | Séries temporais completas de controles Pd–H e testes Pd–D, com as medições acima, protocolo e critérios definidos antes da análise. Um residual térmico isolado não identifica uma origem nuclear. |

Devem acompanhar os dados as unidades, os horários, a resolução e a incerteza dos sensores, as calibrações, a geometria e a composição da célula, além de informações sobre reações laterais e gases armazenados. A estimativa da fração de recombinação não é identificável a partir de um único residual térmico sem hipóteses adicionais.
