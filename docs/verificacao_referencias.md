# Conferência das referências

A primeira rodada foi feita por busca na web, sem texto completo. Depois o autor forneceu PDFs; o que foi lido neles está em "Conferido no texto original". "Registro confirmado" quer dizer que título, periódico, volume e páginas apareceram em índices ou páginas de terceiros.

## Corrigido

| Referência | Problema | Correção |
|---|---|---|
| Park et al. 2020 (TCLab) | Periódico errado (*Processes*) | *Computers & Chemical Engineering* 135, 106736 |
| Kataoka et al. 2024 | Trata de difusão na superfície Pd(111); não sustentava as leis de Arrhenius | Citação removida |
| Lässer & Klatt 1983 | Citado para difusividade; é um estudo de solubilidade | Difusividade agora cita Völkl & Alefeld 1978 |
| Fukai & Ōkuma 1994 | Vacâncias a 5 GPa e 700–800 °C; não sustentava o papel duplo dos defeitos | Texto diz que o papel duplo é uma hipótese |
| Chen et al. 2025 | Lista de autores incompleta | "and others" |
| Benck, Lacher, Lewis, McKubre, Higashino | DOI ou páginas faltando | Completados |

## Registro confirmado, sem mudança

Fleischmann & Pons 1989 (há errata em 263:187, com Hawkins como coautor), Miskelly et al. 1989, Berlinguette et al. 2019, Sharpe 2025, Finger et al. 2022, Kimizuka et al. 2018, Gillespie & Galstaun 1936, Flanagan & Oates 1991 (DOI; autores não apareceram na busca), Storms 2007, Sobol 2001, Saltelli et al. 2010, Kass & Raftery 1995, Kennedy & O'Hagan 2001, Sung & Tuo 2024, Raue et al. 2009.

## Conferido no texto original

| Fonte | Resultado |
|---|---|
| Fleischmann, Pons & Hawkins 1989, com errata | Os nove valores de excesso de calor em `empirical.py` são os da Tabela 1. As potências reconstruídas reproduzem as três colunas da Tabela 2, desde que se use a errata (286 → 143 e 1224 → 308). As linhas de 512 mA/cm² foram medidas em barras de 1,25 cm e reescaladas para 10 cm. |
| Finger et al. 2022 | Os quatro pontos usados são os da Tabela 2. A legenda da Fig. 8 dá 0,518(8) para a fase β a 0,25 MPa, e a tabela dá 0,560(5). Usamos a tabela. Contra 0,518(8), o modelo (0,548) ficaria a 3,7σ, fora do critério de 3σ. |
| Berlinguette et al. 2019 | Confirmados: 420 corridas sem evidência de excesso, limite de 3σ em COP = 1,0825. São amostras Ni–H, não Pd–D. |

Fleischmann et al. citam D = 10⁻⁷ cm²/s para a fase α a 300 K, sem fonte. O modelo usa 4,2 × 10⁻⁷ cm²/s para o deutério a 298 K.

Lidos e citados na discussão da fronteira móvel: Dyck et al. 2024, Souza et al. 2018, Adhoum et al. 2003. Nenhum traz dados que escolham entre os três modelos de transporte.

Völkl & Alefeld 1978: lidas só as duas primeiras páginas do capítulo 12 (321–322). Elas confirmam a referência e a relação D* = Mρ ∂μ/∂ρ (eqs. 12.1–12.4), que fundamenta o fator termodinâmico da fronteira móvel. Os valores para o paládio não estão nessas páginas. Segundo o sumário, estão em:

- 12.3.1, p. 324–326: paládio em baixa concentração;
- 12.4, p. 334–337: altas concentrações (pode ajudar a escolher a lei de transporte);
- 12.5, p. 337–341: dependência do isótopo.

## Não verificado

O autor não conseguiu acesso a estes textos. Os números continuam em uso, marcados com † no artigo e com `UNVERIFIED` no código.

| Fonte | Números afetados | Onde estão |
|---|---|---|
| Völkl & Alefeld 1978 (e Flanagan & Oates 1991, Lässer & Klatt 1983) | D0 e energia de ativação de H e D; fronteiras de fase, Tc, entalpias e pressões de platô | `transport.py`, `benchmarks.py`, tabelas de parâmetros e de benchmarks |
| McKubre & Tanzella 2006 | Marcos de resistência R/R0 | `thermodynamics.py`, `benchmarks.py` |
| Miskelly et al. 1989 | Tabela 2; tensões e potências da reconstrução de Fleischmann–Pons | `empirical.py`, tabela de arquivo |
| Sharpe 2025 | Coeficientes de Van 't Hoff e inversão do cabeçalho "% H2" | JSON de validação, tabela fora da calibração |
| Kimizuka et al. 2018 | Barreiras de 0,230 e 0,206 eV (a de H aparece no resumo) | JSON de validação, tabela fora da calibração |
| Gillespie & Galstaun 1936 | Pressão crítica | JSON de validação, tabela fora da calibração |
| PMC6160979 | Fronteiras a 293 K e solubilidade supercrítica | JSON de validação, tabela fora da calibração |
