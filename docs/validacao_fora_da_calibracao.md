# Validação parcial fora da calibração com dados públicos independentes

Este relatório complementa [`docs/auditoria_medicoes_independentes.md`](auditoria_medicoes_independentes.md) executando testes reproduzíveis de partes isoladas do modelo contra medições experimentais publicadas em acesso aberto que **não foram usadas como âncoras de calibração** em `src/pdd_model/thermodynamics.py` ou `src/pdd_model/benchmarks.py`.

**Escopo epistêmico explícito:** os resultados abaixo auditam exclusivamente a termodinâmica de equilíbrio (`thermodynamics.py`) e os parâmetros de difusão sólida (`radial_diffusion.py`). Eles **não** validam a cinética eletroquímica pulsada, a fração de recombinação (`eta_rec`), o balanço de gases em célula aberta nem qualquer hipótese de calor anômalo ($H_1$).

**Estado da conferência:** a rede bloqueou o acesso às publicações originais nesta auditoria. Os valores transcritos e a atribuição isotópica de Sharpe permanecem pendentes de conferência direta. A independência das barreiras de difusão em relação às fontes dos parâmetros também não foi estabelecida.

As distâncias em σ abaixo dividem o resíduo apenas pela incerteza de composição informada; não incluem incerteza de temperatura ou dos parâmetros do modelo. A comparação das pressões críticas usa o ponto crítico próprio de cada sistema.

## Fontes citadas

Os pontos experimentais estão registrados em [`data/validation/independent_pdd_benchmarks.json`](../data/validation/independent_pdd_benchmarks.json) e reproduzidos via `python3 scripts/run_out_of_sample_validation.py`:

1. **Finger, Hansen & Kohlmann (2022)**, *J. Appl. Crystallogr.* 55(Pt 1), 67–73 (DOI `10.1107/S1600576721012048`, PMCID `PMC8805162`, dados brutos ILL `10.5291/ILL-DATA.5-22-767`): difração de nêutrons *in situ* (D20, ILL Grenoble) com refinamento de Rietveld de $\mathrm{PdD}_x$ a $360(2)\ \mathrm{K}$ entre $0{,}085$ e $2{,}0\ \mathrm{MPa}$ de $\mathrm{D_2}$.
2. **Sharpe (2025)**, *J. Phys. Chem. C* 129(6), 3234–3243 (DOI `10.1021/acs.jpcc.4c06976`, PMCID `PMC11831661`, Tabela 1): isotermas simultâneas de absorção e dessorção de $\mathrm{H_2}$ e $\mathrm{D_2}$ em pó de Pd ($20\text{--}120\ ^\circ\mathrm{C}$). *Nota de auditoria da Tabela 1:* a hipótese de curadoria é que o cabeçalho `% H2` da Tabela 1 esteja invertido numericamente em relação ao texto da Seção V do próprio artigo (a linha rotulada `0 % H2` tem $A_{\mathrm{abs}} = -36{,}6\ \mathrm{kJ/mol}$ e $p(20\ ^\circ\mathrm{C}) = 0{,}015\ \mathrm{bar}$, correspondentes a $\mathrm{H_2}$ puro, enquanto `100 % H2` tem $A_{\mathrm{abs}} = -33{,}7\ \mathrm{kJ/mol}$ e $p(20\ ^\circ\mathrm{C}) = 0{,}075\ \mathrm{bar}$, correspondentes a $\mathrm{D_2}$ puro).
3. **Gillespie & Galstaun (1936) / Al-Mufachi et al. (2018)** (*Membranes* 8(3), 79, PMCID `PMC6160979`): pressão crítica experimental $p_c(\mathrm{Pd\text{--}H}) = 19{,}8\ \mathrm{atm} = 20{,}06\ \mathrm{bar}$ (não usada na calibração), fronteiras $\alpha/\beta$ a $20\ ^\circ\mathrm{C}$ e solubilidade supercrítica de $\mathrm{Pd\text{--}H}$ a $340\ ^\circ\mathrm{C}$ e $7\ \mathrm{bar}$ ($c \approx 0{,}020$).
4. **Kimizuka, Ogata & Shiga (2018)**, *Phys. Rev. B* 97, 014102 (DOI `10.1103/PhysRevB.97.014102`): barreiras experimentais de difusão de H ($0{,}230\ \mathrm{eV}$) e D ($0{,}206\ \mathrm{eV}$) em Pd FCC sem deformação.

## Resultados quantitativos (acertos e discrepâncias expostas)

| Teste fora da calibração | Isótopo | Condição | Experimental | Modelo | Erro relativo | Diagnóstico |
| :--- | :---: | :--- | :---: | :---: | ---: | :--- |
| Difração de nêutrons $x_{\alpha,\mathrm{coex}}$ (Finger 2022) | D | 360 K (coex.) | $0{,}033 \pm 0{,}004$ | $0{,}0377$ | $+14{,}4\%$ ($+1{,}2\sigma$) | Distância $< 3\sigma$ de composição |
| Difração de nêutrons $x_{\beta,\mathrm{coex}}$ (Finger 2022) | D | 360 K (coex.) | $0{,}560 \pm 0{,}005$ | $0{,}5480$ | $-2{,}2\%$ ($-2{,}4\sigma$) | Distância $< 3\sigma$ de composição |
| Difração de nêutrons $x_\alpha$ (Finger 2022) | D | 360 K, 0,85 bar | $0{,}024 \pm 0{,}002$ | $0{,}0369$ | $+53{,}7\%$ ($+6{,}4\sigma$) | **Discrepância exposta** |
| Difração de nêutrons $x_\beta$ alta pressão (Finger 2022) | D | 360 K, 20 bar | $0{,}626 \pm 0{,}006$ | $0{,}7428$ | $+18{,}7\%$ ($+19{,}5\sigma$) | **Discrepância exposta** |
| Pressão de coexistência absorção vs. Maxwell (Finger 2022) | D | 360 K | $2{,}50\ \mathrm{bar}$ (abs.) | $0{,}874\ \mathrm{bar}$ (eq.) | razão $2{,}86\times$ | Absorção vs. equilíbrio; histerese não modelada |
| Banda de histerese $[P_{\mathrm{des}}, P_{\mathrm{abs}}]$ (Sharpe 2025) | D | 20–120 °C | 6 temperaturas | 6/6 dentro da banda | $+21{,}6\%$ vs. média geom. | Consistente com banda |
| Banda de histerese $[P_{\mathrm{des}}, P_{\mathrm{abs}}]$ (Sharpe 2025) | H | 20–120 °C | 6 temperaturas | 0/6 (acima de $P_{\mathrm{abs}}$) | $+67{,}3\%$ vs. média geom. | **Discrepância exposta** |
| Pressão crítica $p_c$ (Gillespie & Galstaun 1936) | H | pontos críticos (experimento 568,45 K; modelo 565 K) | $20{,}06\ \mathrm{bar}$ | $33{,}30\ \mathrm{bar}$ | $+66{,}0\%$ | **Discrepância exposta** |
| Fronteira $c_\alpha$ (PMC6160979 Tabela 1) | H | 293,15 K | $0{,}008$ | $0{,}0171$ | $+113{,}1\%$ | **Discrepância exposta** |
| Fronteira $c_\beta$ (PMC6160979 Tabela 1) | H | 293,15 K | $0{,}607$ | $0{,}6022$ | $-0{,}8\%$ | Consistente ($< 10\%$) |
| Solubilidade supercrítica (PMC6160979 Fig. 4) | H | 613,15 K, 7 bar | $\approx 0{,}020$ | $0{,}0293$ | $+46{,}3\%$ | **Discrepância exposta** |
| Barreira de difusão $E_D$ (Kimizuka 2018) | H / D | 298,15 K | $0{,}230$ / $0{,}206\ \mathrm{eV}$ | $0{,}2301$ / $0{,}2135\ \mathrm{eV}$ | $+0{,}04\%$ / $+3{,}6\%$ | Consistente ($D_{\mathrm{D}}/D_{\mathrm{H}} = 1{,}12$ a 298 K) |

## Principais achados técnicos

1. **Fronteiras da cúpula de miscibilidade a 360 K (Pd–D):** embora `thermodynamics.py` tenha sido calibrado apenas em $c_\alpha, c_\beta$ a $298{,}15\ \mathrm{K}$ e $T_c$, a previsão fora da calibração a $360\ \mathrm{K}$ reproduz $c_\alpha = 0{,}0377$ vs. $0{,}033(4)$ e $c_\beta = 0{,}5480$ vs. $0{,}560(5)$ a menos de três vezes as incertezas de composição registradas, sem propagação das demais incertezas.
2. **Subestimação da rigidez química na fase $\beta$ em alta pressão:** a $360\ \mathrm{K}$ e $20\ \mathrm{bar}$ ($2{,}0\ \mathrm{MPa}$), o polinômio Redlich–Kister de 4ª ordem prevê $x = 0{,}743$ contra $0{,}626(6)$ medido por Rietveld ($+18{,}7\%$). Isso indica que o modelo tende a superestimar o carregamento de equilíbrio na fase $\beta$ sob pressões efetivas elevadas — ponto importante se a termodinâmica for usada para extrapolar $c > 0{,}85$.
3. **Extrapolação para altas temperaturas ($p_c$ e regime supercrítico):** a pressão crítica de $\mathrm{Pd\text{--}H}$ é superestimada em $+66\%$ ($33{,}3\ \mathrm{bar}$ vs. $20{,}06\ \mathrm{bar}$) e a solubilidade a $340\ ^\circ\mathrm{C}, 7\ \mathrm{bar}$ em $+46\%$, sem estabelecer validade quantitativa em qualquer faixa de temperaturas.
4. **Proveniência local completada:** o SHA-256 do terceiro arquivo TCLab (`data/empirical/raw/tclab_siso_long_850s.csv`) foi registrado explicitamente em [`data/empirical/raw/PROVENANCE.md`](../data/empirical/raw/PROVENANCE.md).

Os arquivos de saída reproduzíveis estão em `results/validation/out_of_sample_validation.json`, `results/validation/out_of_sample_point_checks.csv`, `results/validation/out_of_sample_sharpe2025_hysteresis.csv` e `paper/figures/fig12_out_of_sample_validation.{pdf,png}`.

A razão $D_D/D_H=1{,}12$ é uma previsão baseada nas barreiras e prefatores do modelo; a comparação de barreiras isoladas não valida essa razão. A causa da diferença entre pressão de absorção e equilíbrio não pode ser atribuída exclusivamente à histerese com estes dados.
