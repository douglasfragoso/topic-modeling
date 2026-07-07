# Pipeline Híbrido de Modelagem de Tópicos para PT-BR — BERTopic e LDA

> **Relatório consolidado de resultados** — PPGEC/UPE, Processamento de Linguagem Natural 2026.1
> Integrantes: Douglas Ferreira, Felipe Alves, Rafael Herculano
>
> Fontes primárias: `PIPELINE_BERTOPIC_FOLHA.md`, `PIPELINE_TWEETS_BERTOPIC.md`, `PIPELINE_LDA_FOLHA.md`, `PIPELINE_TWEETS_LDA.md`
> Runs de produção: `folha_20260628_221412` (BERTopic), `folha_20260629_004450` (LDA), `tweets_bre2022_20260703_101639` (BERTopic, `reduce_outliers` recalibrado), `tweets_bre2022_20260701_214134` (LDA)

---

## 1. Contexto e Motivação

**Problema real escolhido:** o volume de textos em português brasileiro cresce exponencialmente em redes sociais, portais governamentais e mídias jornalísticas, tornando a análise manual inviável. Modelagem de tópicos é a técnica de PLN que extrai temas latentes automaticamente, transformando "ruído" textual em inteligência estratégica.

**Por que é relevante:** existem dois paradigmas dominantes — o probabilístico clássico (LDA, Blei et al. 2003) e o neural semântico (BERTopic, Grootendorst 2022). A literatura recomenda genericamente "LDA para texto longo formal, BERTopic para texto curto informal", mas **raramente quantifica essa fronteira em PT-BR com evidência empírica**. Falta um guia operacional que diga, para cada combinação corpus × modelo, quais ajustes de pré-processamento e hiperparâmetros são necessários para o algoritmo entregar tópicos coerentes. Este trabalho preenche essa lacuna com dois corpora PT-BR contrastantes e um protocolo de avaliação reproduzível (seed=42, saídas versionadas, rastreabilidade end-to-end via `post_id`).

---

## 2. Problema e Objetivos

**Pergunta de pesquisa:** como garantir máxima coerência e interpretabilidade temática em textos curtos e longos em PT-BR, escolhendo entre BERTopic e LDA, e quais ajustes cada algoritmo exige por tipo de corpus?

**O que o sistema resolve:** valida empiricamente quando usar (e quando não usar) cada modelo em 2 datasets e documenta o padrão de modificações que cada algoritmo exige por classe de corpus.

**Objetivos específicos alcançados:**

1. Mapear o comportamento de BERTopic e LDA em 2 corpora PT-BR contrastantes:
   - **Folha de S. Paulo 2024** — jornalístico longo (~166k artigos brutos; amostra de 5k; ~376 tokens/doc lematizado; 10 editorias balanceadas como ground truth externo);
   - **Tweets BR Eleições 2022** — social curto (Zenodo 14834749; 200k brutos → 20k amostrados → **8.811** após dedup/langdetect; mediana de 19 palavras/tweet).
2. Documentar bugs críticos descobertos e produzir regras de configuração reproduzíveis (Seção 6).
3. Avaliar por métricas automáticas: C_v (Röder et al. 2015), Topic Diversity (Dieng et al. 2020), Exclusividade c-TF-IDF, taxa de outliers/cobertura, perplexidade (LDA).

---

## 3. Método e Arquitetura

### Pipeline geral (3 módulos, transferência versionada "latest-wins")

```
01-preprocessing  →  02-embeddings  →  03-topic-modeling
corpus_limpo.csv     embeddings .npy    BERTopic + LDA + naming LLM
```

Convenções: seed global 42, UTF-8, `post_id` preservado end-to-end, saídas em subdiretórios carimbados (nunca sobrescreve runs), configuração central em `params.yaml`.

### BERTopic

```
docs → qwen3-embedding:8b (4096d, Ollama) → UMAP (5d, cosine, min_dist=0)
     → HDBSCAN → c-TF-IDF + MMR (diversity=0.2)
     → reduce_outliers → update_topics → reduce_topics(25) → update_topics   [4 etapas — ordem obrigatória]
     → macro-temas (Ward sobre embeddings de tópico, macro_k=10)
     → nomeação LLM
```

**Configuração calibrada por corpus** (achado central — a config não transfere entre tipos de texto):

| Parâmetro | Folha (texto longo) | Tweets (texto curto) |
|---|---|---|
| `umap.n_neighbors` | **10** | **15** |
| `hdbscan.min_cluster_size` | **8** | **30** |
| `cluster_selection_method` | **eom** | **leaf** (oposto da Folha) |
| `reduce_topics_nr` | 25 (K=24) | 25 (K=24 — ótimo coincidiu) |
| `reduce_outliers` | c-tf-idf, threshold=0.15 | c-tf-idf, **threshold=0.05** (recalibrado sob a estrutura leaf/mcs=30) |

Calibração via sweeps sistemáticos: **180 combinações** estruturais (Folha) e **108** (tweets), mais sweeps de estratégia (5 mecanismos de `reduce_outliers`) e de threshold (6 valores) — os sweeps de outliers dos tweets foram **re-executados** sob a estrutura calibrada em 2026-07-03, depois que a primeira rodada (sob a estrutura antiga) se mostrou desatualizada (ver Seção 4.1, Camada 3). Mecanismo `bertopic_overrides` por corpus no `params.yaml` evita que a calibração de um corpus sobrescreva a do outro.

### LDA

```
docs → spaCy pt_core_news_lg (lematização) → gensim Dictionary
     → filter_extremes(no_below=5, no_above=0.5)
     → grid search K ∈ {3,5,7,8,10,12,15,20,25,30} por C_v
     → grid alpha × eta (15 combinações)
     → LdaMulticore (passes=20, seed=42) → nomeação LLM
```

| Parâmetro | Folha | Tweets |
|---|---|---|
| K (pico C_v do grid) | **20** (C_v 0.552; plateau 20–30) | **20** (C_v 0.430; pico interior genuíno) |
| alpha / eta | symmetric / 0.01 | 0.1 / None |
| Vocabulário final | 17.303 palavras | 2.617 palavras |

LDA treina na amostra de 5k (Folha) por custo do BoW; BERTopic treina no corpus completo aproveitando embeddings pré-computados. A C_v dos dois usa **os mesmos 5k documentos** (mesma seed) — coerências diretamente comparáveis.

### Nomeação de tópicos via LLM

`gemma2:2b-instruct-q4_K_M` local (Ollama), modelo lido de `params.yaml > llm.model`. Prompt PT-BR com: 50 keywords por tópico, **3 documentos representativos** (centróide do cluster no BERTopic; maior probabilidade θ no LDA), few-shot com diacríticos, regra "TEMA GERAL" anti-over-specification, **anti-redundância acumulativa** (nomes já atribuídos entram no prompt seguinte; maiores tópicos nomeados primeiro) e deduplicação pós-geração.

---

## 4. Protocolo de Investigação — Sweeps e Grid Searches

Nenhum hiperparâmetro do pipeline foi escolhido "no olho": cada valor da configuração final é resultado de uma varredura sistemática, pontuada por um **composite score multi-objetivo** (média normalizada de C_v + Exclusividade + cobertura + Topic Diversity), com resultados persistidos em CSV e sweeps controlados por flags no `params.yaml` (desligados por padrão após a calibração, para que o "Run All" de produção seja barato). Essa disciplina é o que permite repetir o protocolo em um novo corpus e chegar a uma configuração defensável — o "padrão ouro" de investigação por tipo de dataset.

### 4.1 BERTopic — investigação em 5 camadas

A ordem das camadas é deliberada: **estrutura → granularidade → outliers → macro-temas → robustez de métricas**. Cada camada isola um fator e congela os anteriores, evitando que efeitos se confundam.

#### Camada 1 — Sweep estrutural UMAP/HDBSCAN (`sweep_bertopic_grid`)

É o sweep mais caro: cada combinação exige um refit completo (UMAP + HDBSCAN + c-TF-IDF). Rodou com `reduce_outliers="off"` de propósito — para medir o efeito **puramente estrutural**, sem o pós-processamento mascarar diferenças.

| | Folha | Tweets |
|---|---|---|
| Grid | `n_neighbors` {10,15,20} × `mcs` {8,15,25,30,35,40} × `csm` {leaf,eom} × `reduce_nr` {10..30} | idem + `min_samples` {null,5,15} |
| Volume | **180 combinações** | **108 refits** × 5 `reduce_nr` = **540 linhas** |
| Vencedor (composite) | `nn=10, mcs=8, eom, nr=25` → **0.843** | `nn=15, mcs=30, leaf` → **0.841** |

**Achado central:** os vencedores são **opostos**. Para a Folha (texto longo, editorias bem definidas), EOM com clusters pequenos preserva as "ilhas semânticas" finas; para tweets (texto curto e repetitivo, hashtags virais), LEAF com clusters grandes captura melhor as ilhas densas e numerosas. É a evidência empírica de que a config estrutural **não transfere** entre tipos de texto — daí o mecanismo `bertopic_overrides` por corpus.

**Lição metodológica importante:** a média global do grid enganava. Na Folha, LEAF vencia na média agregada (puxada pelos `mcs` grandes), mas no **ponto de operação** (mcs=8/nr=25) o EOM domina em C_v (+0.039), Diversity (+0.025) e outliers (−7.6pp), de forma consistente nos 3 valores de `n_neighbors`. A decisão foi tomada no regime de operação, não na média — e só foi corrigida porque uma revisão recomputou todas as tabelas a partir do CSV bruto e descobriu que a tabela original (que apontava LEAF) não era reproduzível.

#### Camada 2 — Granularidade (`reduce_topics_nr`)

Varrida "de graça" dentro do grid (é pós-processamento, sem refit): valores 10–30 sobre cada fit estrutural. Critério: melhor equilíbrio C_v + Diversity na faixa K∈[20,30], com validação qualitativa:

- **nr=30** deixava tópicos duplicados na Folha (T10 "política de desmatamento" vs T24 "dados INPE" — mesmo tema em ângulos político/técnico);
- **nr=10** (K=9) tinha as melhores métricas absolutas, mas é grosseiro demais para análise de dissertação ("política", "esporte" e "economia" virariam blocos sem distinção analítica);
- **nr=25 (K=24)** venceu nos dois corpora — coincidência de critério, não de granularidade real (K=24 para 8,8k tweets é proporcionalmente muito mais fino que K=24 para os artigos da Folha).

#### Camada 3 — Pós-processamento de outliers (2 sweeps encadeados)

O HDBSCAN deixa 26–42% dos documentos sem tópico (id=−1). O `reduce_outliers` reatribui parte deles, e foi calibrado em duas etapas:

1. **Sweep de estratégias** (`sweep_outlier_strategies`): as 5 estratégias (`off`, `c-tf-idf`, `embeddings`, `probabilities`, `distributions`) com threshold=0, cada uma aplicada a um **deepcopy do mesmo modelo base** — isola o mecanismo de decisão sem pagar refit. Achado (idêntico nos 2 corpora): threshold=0 derruba C_v ~15% em todas (reatribuição forçada contamina o c-TF-IDF com docs ambíguos), e **`c-tf-idf` é o melhor mecanismo** — decidir pela similaridade vocabular doc↔tópico é mais estável que distância no espaço 4096d.
2. **Sweep de threshold** (`sweep_outlier_threshold`): com a estratégia fixa, varre a similaridade mínima {0, 0.05, 0.10, 0.15, 0.20, 0.30}. Na Folha, **0.15** venceu no composite (0.776 vs 0.762 do 0.20): é o ponto de trade-off genuíno — 0.20/0.30 são estatisticamente equivalentes a não fazer nada, e 0.15 recupera +5.4pp de cobertura com Diversity superior.

**Lição aprendida (a mais cara do projeto):** esses dois sweeps são **dependentes da estrutura**. Nos tweets, eles rodaram inicialmente sob a estrutura antiga (`nn=10/mcs=8/eom`); quando a estrutura calibrada (`nn=15/mcs=30/leaf`) entrou em produção, o `c-tf-idf/0.15` herdado passou a reatribuir só 9,6% dos outliers (37,6% finais vs 25,9% do baseline). Regra que fica para o protocolo: **sempre que a Camada 1 mudar, re-rodar a Camada 3**.

**Correção aplicada (2026-07-03):** os dois sweeps foram re-executados sob `nn=15/mcs=30/leaf`. `c-tf-idf` se reconfirmou como melhor estratégia (C_v 0.492 vs 0.42–0.46 das outras 4), mas o threshold ótimo mudou de **0.15 para 0.05** (composite 0.832 vs 0.724) — clusters `leaf`/`mcs=30` deixam os outliers vocabularmente mais próximos dos tópicos vizinhos, então um threshold baixo já captura a maioria das reatribuições corretas. O run de produção recalculado confirmou a projeção do sweep: outlier_rate **37.6% → 16.5%** (cobertura 62.4% → 83.5%), com C_v/Diversity/Exclusividade praticamente inalterados (Δ < 0.02 em todas). Detalhes em `PIPELINE_TWEETS_BERTOPIC.md §18`.

#### Camada 4 — Macro-temas (`macro_k` sweep)

Clustering hierárquico Ward sobre os **embeddings dos tópicos** (centróides ponderados por c-TF-IDF) cria um segundo nível de granularidade para apresentação. O sweep varreu `macro_k` de 4 a 12, avaliando o **equilíbrio da distribuição de subtemas** (tamanho do maior grupo, número de singletons) — não uma métrica automática, mas inspeção estruturada da distribuição:

| macro_k (Folha) | Distribuição | Avaliação |
|---|---|---|
| 4–6 | [12, ...] | 1 grupo domina com 12 subtópicos |
| **10** | **[9,3,2,2,2,2,1,1,1,1]** | escolhido — 9 macros bem individualizados + 1 catch-all |
| 12 | [8,3,2,...] com 6 singletons | fragmentação excessiva |

A validação foi **externa**: cruzamento macro × editorias originais da Folha (ground truth) — 9 de 10 macros coerentes; o catch-all ("cotidiano e política BR") foi documentado como ressalva estrutural, com `macro_k=7` como alternativa. Nos tweets, o mesmo procedimento revelou o análogo (Macro 9 com 7 subtópicos, **39% do corpus** — 3.466/8.811 docs, conferido em `bertopic_macro_temas.csv`).

#### Camada 5 — Robustez por top-N

As métricas foram recomputadas variando o número de keywords avaliadas (top-10 a top-100), gerando `bertopic_robustness_topn.csv`. Dois resultados: (1) definiu **C_v @ top-10** como o valor a reportar (padrão Röder et al. 2015, comparável com a literatura); (2) **expôs o bug do FREX** — que deveria cair com mais keywords e ficou constante (~0.98) em todo top-N, nos dois corpora, levando à decisão de não reportá-lo.

### 4.2 LDA — grid searches em 2 estágios

O LDA tem menos knobs (K, α, η), e todos foram resolvidos por grid search **por corpus** (não precisa de mecanismo de override — os grids rodam nas células do próprio notebook, com cache):

#### Estágio 1 — Grid de K por C_v (`grid_search_k`)

K ∈ {3, 5, 7, 8, 10, 12, 15, 20, 25, 30}, `passes=20`, seed=42. Resultado cacheado em `lda_metrics.csv` no diretório-base (reutilizado entre runs — refit de ~13min só na primeira vez).

| | Folha | Tweets |
|---|---|---|
| Pico C_v | **K=20** (0.552) | **K=20** (0.430) |
| Leitura | plateau K=20–30 (0.543–0.552) confirma robustez; ~2 subtópicos por editoria | pico **interior** genuíno (cai em 25 e 30) — contrariou a expectativa de K menor para corpus mono-evento; a polarização gera múltiplos sub-discursos (STF, orçamento secreto, caminhoneiros, Capes...) |

#### Estágio 2 — Grid alpha × eta (`grid_search_alpha_eta`)

Com K=20 fixo: 5 alphas {symmetric, asymmetric, 0.01, 0.1, 0.5} × 3 etas {None, 0.01, 0.1} = 15 combinações, `passes=10` (estimativa rápida para comparação relativa; o treino final usa 20). Cache em `lda_alpha_eta_grid.csv`.

| | Folha | Tweets |
|---|---|---|
| Vencedor | `alpha=symmetric, eta=0.01` (C_v 0.5101) | `alpha=0.1, eta=None` (C_v 0.3883) |
| Padrão | `eta=0.01` domina o top-3: prior esparso força vocabulário exclusivo por tópico (correto para editorias com léxico próprio), ao custo de +15–25% de perplexidade — trade-off aceito porque C_v mede interpretabilidade | vencedores diferentes da Folha — mais uma evidência de que a calibração é por corpus |

**Análise de alavancas:** o grid α×η é refinamento marginal — o range de C_v dentro dele é 0.013 (2,6%), enquanto a escolha de K move 0.182 (K=3 → K=20). O K é a alavanca dominante; quando bem calibrado, a estrutura de tópicos é robusta ao prior. Por isso o protocolo investe o custo computacional no grid de K (`passes=20`) e economiza no de priors (`passes=10`).

Após os grids, o **treino final** roda com `passes=20` e a C_v é **recomputada no modelo final** — é esse o valor reportado (a C_v do grid serve só para comparação relativa entre K).

### 4.3 O que mais compõe o "padrão ouro" do protocolo

Além dos sweeps, um conjunto de garantias transversais sustenta a comparabilidade e a reprodutibilidade:

1. **Mesma base de C_v entre modelos:** LDA e BERTopic calculam coerência sobre **os mesmos 5.000 documentos** (índices idênticos via `np.random.RandomState(42)` com o mesmo `len(docs)`) — as C_v são diretamente comparáveis mesmo com volumes de treino distintos.
2. **Mesma implementação de exclusividade:** o LDA usava uma exclusividade binária não comparável; foi corrigido na auditoria para `compute_exclusivity_ctfidf` aplicada à matriz φ completa — mesma escala do BERTopic (na Folha; nos tweets a unificação ficou pendente).
3. **Mesmo pipeline de nomeação:** LLM, prompt, few-shot, anti-redundância e deduplicação idênticos nos dois modelos — só muda a fonte dos documentos representativos (centróide de embeddings vs. maior θ).
4. **Revisão independente com recomputação:** todas as tabelas de sweep foram recomputadas a partir dos CSVs brutos; isso pegou uma tabela não reproduzível e inverteu uma decisão de configuração (leaf→eom na Folha).
5. **Caches e rastreabilidade:** grids cacheados em CSV no diretório-base (pulam refit em re-runs); cada run registra a versão exata do corpus e dos embeddings usados; sweeps desligados por padrão no `params.yaml` após calibração.
6. **Ressalva de seed única declarada:** todos os sweeps rodaram com seed=42 (single-seed); a coluna Stability fica NaN e a validação multi-seed está registrada como trabalho futuro — limitação aceita e documentada, não escondida.

### 4.4 Receita resultante por tipo de dataset

O produto final da investigação — o padrão de ajustes que a pergunta de pesquisa pedia:

| Decisão | Texto longo formal (Folha) | Texto curto social (Tweets) |
|---|---|---|
| Lematização | **sim** (spaCy; docs = `text_lemma` + emojis) | **não** (distorce gírias/hashtags; usa `message` limpo) |
| Emojis | demojizados e injetados como tokens | demojizados no preprocessing (viram keywords legítimas, ex. T20) |
| HDBSCAN | **eom + mcs pequeno (8)** — preserva ilhas finas | **leaf + mcs grande (30)** — ilhas densas e numerosas |
| UMAP `n_neighbors` | 10 (vizinhança local para clusters compactos) | 15 |
| `min_samples` | null (= mcs) | knob mais crítico para taxa de outliers em texto curto |
| `reduce_topics_nr` | 25 (K=24) | 25 (mesmo critério, coincidiu) |
| `reduce_outliers` | c-tf-idf / 0.15 (validado por composite) | c-tf-idf / **0.05** (recalibrado por composite sob a estrutura leaf/mcs=30) |
| LDA: K | 20 (grid; plateau 20–30) | 20 (grid; pico interior) |
| LDA: α / η | symmetric / 0.01 | 0.1 / None |
| Stopwords | iterativas (descobertas nos rankings c-TF-IDF, ex. `quot`, `seta`), não pré-definidas | hashtags/handles **mantidos** (carregam a semântica do evento) |

---

## 5. Resultados e Métricas

### Avaliação quantitativa — 4 runs de produção

| Métrica | Folha BERTopic | Folha LDA | Tweets BERTopic | Tweets LDA |
|---|---|---|---|---|
| Run | `0628_221412` | `0629_004450` | `0703_101639` | `0701_214134` |
| K tópicos | 24 | 20 | 24 | 20 |
| **C_v** | **0.620** (top-10) | **0.657** | **0.679** (top-20) | **0.527** |
| Topic Diversity (Dieng) | 0.892 | 0.770 | 0.929 | 0.71 |
| Exclusividade | 0.542 (c-TF-IDF) | 0.457 (c-TF-IDF, comparável) | 0.778 (c-TF-IDF) | 0.817 (⚠ método distinto) |
| Coerência Semântica | 0.667 | — | 0.656 | — |
| Outliers / Cobertura | 21.7% / 78.3% | **0% / 100%** | **16.5% / 83.5%** | **0% / 100%** |
| Perplexidade (treino) | — | 3431 | — | — |

> **FREX não é reportado**: saturado (~0.97–0.99, constante em todo top-N) nos dois corpora — bug confirmado em `compute_frex_score`, pendente de auditoria.
>
> **Nota sobre o run de tweets BERTopic:** os números acima já refletem a recalibração do `reduce_outliers` (threshold 0.15→0.05) feita em 2026-07-03 — ver Seção 4.1 Camada 3 e `PIPELINE_TWEETS_BERTOPIC.md §18`. Cobertura subiu de 62.4% para 83.5% com custo desprezível em qualidade (C_v −0.003, Exclus −0.017).

### Principais achados

1. **A configuração estrutural não transfere entre tipos de texto.** Para texto longo jornalístico, EOM com clusters pequenos (mcs=8) vence; para tweets, LEAF com clusters grandes (mcs=30) domina — o oposto. Nos tweets, a calibração específica melhorou C_v em **+0.05 a +0.12** em todos os top-N vs. herdar a config da Folha.
2. **Triangulação metodológica na Folha:** LDA (C_v 0.657) e BERTopic (0.620) convergem em coerência e em temas (política, covid, desmatamento, copa, economia...), fortalecendo a validade. A validação contra as 10 editorias (ground truth) mostrou 9 de 10 macro-temas coerentes.
3. **Trade-off estrutural LDA × BERTopic:** LDA atribui 100% dos documentos (distribuição θ suave, distribuição equilibrada de 3,0%–8,3% por tópico nos tweets); BERTopic entrega tópicos mais exclusivos e diversos, ao custo de outliers — reduzido a 21.7% na Folha e **16.5% nos tweets** após a recalibração do `reduce_outliers` (Seção 4.1, Camada 3).
4. **Texto curto favorece o BERTopic em coerência relativa** (C_v tweets 0.679 > Folha 0.549 no mesmo top-20), enquanto **no LDA a relação se inverte** (Folha 0.657 > tweets 0.527) — o BoW se beneficia do vocabulário jornalístico rico; hashtags/gírias favorecem embeddings.

### Análise qualitativa dos erros

**Nomeação LLM:** o pipeline inicial (1 doc arbitrário, 25 keywords) errou **7 de 29 tópicos (24%)** — o LLM ancorava em eventos pontuais (ex.: tópico de cinema nomeado "Festa Literária Internacional de Paraty" por causa de 1 documento sobre a FLIP). Com o prompt refinado: **0 erros críticos** em todos os runs finais.

**Ressalvas estruturais remanescentes (de clustering, não de nomeação):**

| Caso | Corpus/Modelo | Natureza |
|---|---|---|
| T7 "Cidades e pandemia" — grab-bag SP (leitos, metrô, energia) | Folha BERTopic | Catch-all estrutural; interpretar como cotidiano-SP |
| Macro 2 com 9 subtópicos (2.272 docs) | Folha BERTopic | Catch-all do agrupamento hierárquico no regime mcs=8/eom |
| T0 pró-Bolsonaro difuso (1.089 docs, exclusividade 0.459) | Tweets BERTopic | Cluster denso central absorve discurso genérico; cresceu com a recalibração do threshold (mais outliers reatribuídos a ele) |
| Macro 9 com 7 subtópicos (39% do corpus, 3.466/8.811 docs) | Tweets BERTopic | Mesmo fenômeno catch-all da Folha |
| T9 e T13 ambos nomeados "Lula e Bolsonaro" | Tweets LDA | Keywords distintas (tom emocional vs. acusatório), mas rótulo genérico — revisão manual recomendada |
| T8 "Literatura e história do homem" — grab-bag | Folha LDA | Tópico genuinamente misto (característica do BoW) |
| Tokens residuais: `seta`, `the` (Folha LDA), `tar` (tweets LDA) | LDA | `stopwords_emojis` só alcança o CountVectorizer do BERTopic, não o BoW do gensim |

Veredito qualitativo: **todos os 24+20+24+20 tópicos finais são interpretáveis** — nenhum tópico-lixo em nenhum dos 4 runs.

---

## 6. Desafios e Soluções

| # | Obstáculo | Solução | Evidência do ganho |
|---|---|---|---|
| 1 | **Entidades HTML mal decodificadas** (`&eacute;` → token `eacute`) contaminando vocabulário e nomes de tópicos | `html.unescape` no 01-preprocessing; pipeline 01→02→03 re-rodado | C_v do LDA Folha: 0.618 → **0.657** (+6.3%) |
| 2 | **Nomeação LLM ancorava em eventos pontuais** (24% de erro) | 3 docs do centróide/θ, 50 keywords, few-shot PT-BR, regra TEMA GERAL, anti-redundância acumulativa, dedupe | 7/29 erros → **0 erros críticos** |
| 3 | **`ValueError` no gensim** quando as top-N keywords de um tópico caem 100% em bigramas fora do dicionário unigrama | `try/except ValueError → NaN` em `_bertopic_sweep_metrics()` (protege os 3 sweeps) | 1 única linha NaN em 540 no re-run — fix exercitado sem mascarar outros erros |
| 4 | **Wiring bug do override por corpus:** `bertopic_overrides` declarado no `params.yaml` mas a célula não chamava `apply_bertopic_overrides` — tweets rodavam silenciosamente com a config da Folha | Chamada adicionada; run de produção refeito | outlier_pre previsto (41.6%) e K=24 confirmados no run calibrado |
| 5 | **Tabela de sweep não reproduzível** apontava LEAF como vencedor na Folha | Recomputação do CSV bruto (revisão NLP Engineer) inverteu para **EOM** (o LEAF real ocupava rank 45/72) | Config final `10/8/eom/25`, composite 0.843 |
| 6 | **`min_topic_size=25` com `mcs=8`** descartava silenciosamente clusters de 8–24 docs antes do `reduce_topics` | `min_topic_size = mcs = 8` | Taxa de outliers deixou de ser inflada artificialmente |
| 7 | **Atrito de 40–70% no pré-processamento dos tweets** (dedup de RT + langdetect): 2000/mês rendeu só 4.240 tweets | Sobre-amostragem `n_per_category` 2000 → **5000** | Corpus final de 8.811 tweets em 4 meses |
| 8 | **Setembro/2022 ausente** do dataset bruto (0 tweets nos 200k) | Removido das categorias-alvo; cobertura documentada como ago/out/nov/dez | Análise temporal honesta |
| 9 | **Conflito de dependências:** scikit-learn ≥1.6 remove `force_all_finite` e quebra umap-learn/hdbscan | Pin `scikit-learn==1.5.2` em `requirements.txt` | `BERTopic.fit_transform()` funcional |
| 10 | **reduce_outliers com threshold=0** derruba C_v ~15% (reatribuição forçada de docs ambíguos) | Sweep de threshold; **0.15** escolhido por composite multi-objetivo (cobertura + C_v + Diversity + Exclus) | Folha: cobertura 67.3% → 78.3% mantendo C_v |
| 11 | **`reduce_outliers` dos tweets herdava threshold calibrado para a estrutura errada** — `c-tf-idf/0.15` (calibrado sob `nn=10/mcs=8/eom`) reatribuía só 9,6% dos outliers na estrutura de produção (`nn=15/mcs=30/leaf`), deixando 37,6% sem tópico | Sweeps de estratégia/threshold re-executados sob a estrutura correta; novo composite apontou **threshold=0.05** | outlier_rate 37.6% → **16.5%** (cobertura 62.4% → 83.5%), com C_v/Diversity/Exclus quase inalterados (Δ < 0.02) |

---

## 7. Considerações Finais

### Limitações do sistema

1. **FREX inutilizável** — saturado (~0.97–0.99, invariante ao top-N) nos dois corpora; bug em `compute_frex_score`. Não reportar até auditoria.
2. **Estabilidade não validada formalmente** — todos os runs e sweeps usaram seed única (42); a estabilidade Jaccard multi-seed está desativada por design (`stability_seeds=[42]`).
3. **Métricas não unificadas entre modelos nos tweets** — a exclusividade do LDA-tweets usa método distinto do BERTopic; comparação direta exige implementação única.
4. **Perplexidade in-sample** — calculada sobre o próprio treino; reportar como "perplexidade de treino", não como generalização.
5. **Tokens residuais no LDA** (`seta`, `the`, `tar`) — o filtro de stopwords custom não alcança o BoW do gensim; sem fix sem reescrever a lematização.
6. **Macro-temas com catch-all** — o agrupamento hierárquico produz um macro-grupo grande e heterogêneo em ambos os corpora (9 subtópicos na Folha; 7 nos tweets, 30% do corpus); limitação metodológica documentada, com `macro_k=7` como alternativa.
7. **Validação cruzada entre corpora** (rodar cada modelo no corpus do outro), prevista na proposta inicial, não foi executada — o escopo convergiu para calibração própria por corpus, que se mostrou mais informativa.
8. **`top_n=10` retorna NaN na célula de robustez dos tweets** — mesmo bug de bigramas fora do dicionário unigrama (item 3 dos Desafios), mas na célula principal (fora do `try/except` que já protege os 3 sweeps). Não afeta o valor reportável (top-20).

> **Resolvida nesta rodada (2026-07-03):** a descalibração do `reduce_outliers` dos tweets (outliers em 37.6%) — ver item 11 da Seção 6 e a nota na tabela da Seção 5. Era a maior pendência quantitativa do relatório anterior.

### Melhorias futuras

1. **Estabilidade multi-seed**: adicionar seeds a `stability_seeds`/`param_sweep_seeds` (ex.: `[42, 123, 456]`) para reportar Jaccard e validar a robustez de K e da config estrutural.
2. **Auditar `compute_frex_score`** para reabilitar (ou descartar formalmente) o FREX.
3. **Unificar implementação de exclusividade/coerência** entre LDA e BERTopic nos tweets para comparação apples-to-apples na dissertação.
4. **Revisar manualmente T9 vs. T13** do LDA-tweets (renomear com mais especificidade ou fundir).
5. **Proteger a célula principal de robustez** (`bertopic_robustness_topn`) com o mesmo `try/except ValueError` dos sweeps (o `top_n=10` continua retornando NaN mesmo após a recalibração).
6. **Explorar a análise temporal** já gerada (heatmap mês × tópico nos tweets; análise por editoria na Folha) como seção qualitativa da dissertação.

---

## 8. Conclusões — Síntese e Guia de Decisão

Esta seção fecha a pergunta de pesquisa com o guia operacional que o objetivo pedia, sintetizando os quatro runs de produção e o protocolo das Seções 4–6.

### 8.1 Quando usar (e quando NÃO usar) cada modelo

A evidência decisiva é a **inversão da coerência na mesma base (top-20)**: em texto longo, LDA (0.657) supera BERTopic (0.549); em texto curto, BERTopic (0.679) supera LDA (0.527). A relação se inverte com a classe de corpus — não é preferência de ferramenta, é propriedade do dado.

| Classe de corpus | Modelo recomendado | Quando NÃO usar o outro | Evidência |
|---|---|---|---|
| **Texto longo, formal, léxico de editoria** (Folha) | **LDA como default**, BERTopic como complemento semântico | Não pague o custo do BERTopic só por coerência: ele não supera o LDA aqui (0.620 vs 0.657) | LDA: C_v 0.657, 100% de cobertura, K por grid cacheado (~13 min só na 1ª vez), θ rastreável por doc. BERTopic agrega exclusividade (0.542 vs 0.457), diversidade (0.892 vs 0.770) e macro-temas semânticos |
| **Texto curto, informal, hashtags/gírias** (Tweets) | **BERTopic**, LDA só como baseline rastreável | Não confie no LDA para coerência máxima em texto curto: o BoW esparso limita (0.527) | BERTopic: C_v 0.679, diversidade 0.929 (vs 0.71), outlier como sinal (16.5%). LDA continua útil por cobrir 100% e ser auditável |

Na Folha, os dois modelos **convergem** em temas e coerência (triangulação que valida a metodologia); nos tweets, **divergem em qualidade** (o que valida a escolha do modelo). A escolha dos dois corpora é o que torna o resultado generalizável para "texto longo formal" vs. "texto curto social".

### 8.2 O padrão de pré-processamento: cada algoritmo carrega o ônus em uma camada distinta

Este é o produto central do objetivo "documentar o padrão de modificações que cada algoritmo exige". O achado, mais nítido do que "cada corpus é diferente":

- **LDA carrega o ônus na camada de texto/vocabulário.** Em texto longo ele *exige* normalização linguística pesada (lematização spaCy, `filter_extremes`, stopwords iterativas, `html.unescape`) e responde a ela (o fix de entidades HTML sozinho moveu C_v 0.618→0.657, +6.3%). Em texto curto a mesma receita **atrapalha**: lematizar distorce gírias/hashtags, e o filtro de stopwords custom *nem alcança* o BoW do gensim (daí os resíduos `seta`, `the`, `tar`). O LDA precisa de muito pré-processamento onde funciona e não consegue aplicar o que precisaria onde é fraco.
- **BERTopic carrega o ônus na camada estrutural/de clustering, não no texto.** O embedding absorve a semântica, então o texto entra quase cru (tweets: `message` limpo, sem lematização; Folha: `text_lemma`+emojis). O que ele exige calibrar são hiperparâmetros de estrutura — e é aí que está a segunda evidência central: **`eom`+mcs=8 (Folha) vs `leaf`+mcs=30 (tweets), literalmente opostos**, mais a dependência `reduce_outliers`↔estrutura que custou a recalibração 0.15→0.05.

Enunciado para a dissertação: *o LDA demanda engenharia de vocabulário e degrada quando o corpus não a permite; o BERTopic demanda engenharia de clustering e é robusto ao pré-processamento textual — a configuração estrutural é que não transfere entre classes de corpus.* A receita completa está na Seção 4.4.

### 8.3 Trade-off operacional (custo, rastreabilidade, supervisão)

- **BERTopic é mais caro, mas o custo não está na limpeza de texto** (essa é barata): está em **computar embeddings 4096d + o sweep estrutural com refit** (180 combinações na Folha, 108 nos tweets). O LDA cacheia o grid de K; o BERTopic paga um refit completo por combinação. Essa é a assimetria de tempo real.
- **LDA vence em velocidade de investigação de K e em rastreabilidade** (grid cacheado; θ suave por documento; 100% de cobertura auditável). É o modelo para quem precisa de resultado defensável e reproduzível linha a linha.
- **BERTopic vence em ser totalmente não supervisionado e em tratar outliers como sinal** (documento genuinamente sem tópico não é forçado a um), com o `reduce_outliers` funcionando como dial cobertura↔pureza.
- **Nomeação via LLM é o resultado metodológico mais limpo** justamente porque é uma tarefa *verificável* (nome bom vs. ruim é inspecionável): 7/29 erros → 0 erros críticos nos 4 runs finais.

### 8.4 Validação ponto a ponto das conclusões do autor

Antes de fechar o guia de decisão, as conclusões informais registradas pelo autor durante a análise dos 4 runs foram confrontadas com os números da Seção 5 e com o `params.yaml`. Todas se confirmam, com um ajuste de precisão que vale para a redação final da dissertação:

- ✅ **"A Folha rodou bem em BERTopic e em LDA"** — confirmado; o ponto mais forte é que os dois modelos **convergem** (triangulação: C_v 0.620 e 0.657, mesmos temas principais — política, covid, desmatamento, copa, economia).
- ✅ **"Nos tweets, o BERTopic rodou bem e o LDA teve resultado considerável"** — confirmado: C_v 0.679 (BERTopic) vs. 0.527 (LDA) no mesmo top-20. "Considerável" é o termo correto — não é um resultado descartável, mas é claramente inferior ao BERTopic no mesmo corpus.
- ⚠️ **"O BERTopic demora muito mais no pré-processamento e no grid search"** — precisão necessária para a dissertação: o custo não está na limpeza de texto (essa etapa é barata para o BERTopic — ver §8.2); está em **computar embeddings 4096d e no refit por combinação do sweep estrutural** (180 combinações na Folha, 108 nos tweets). O LDA cacheia o grid de K (`lda_metrics.csv`); o BERTopic paga um refit completo a cada combinação testada. É aí que mora a assimetria real de tempo (ver §8.3).
- ✅ **"Ganhamos com os outliers (tê-los) e com o modelo ser não supervisionado"** — confirmado: o outlier é *feature*, não defeito (um documento genuinamente sem tópico não é forçado a um), e o `reduce_outliers` funciona como dial cobertura↔pureza (16.5% de outliers nos tweets após a recalibração da Seção 4.1, Camada 3).
- ✅ **"O LDA ganha em velocidade para investigar K e em rastreabilidade"** — confirmado: grid de K cacheado (~13 min só na primeira vez), distribuição θ suave e auditável por documento, 100% de cobertura.
- ✅ **"A nomeação via LLM funcionou bem"** — confirmado pela evidência: 7/29 erros (24%) no pipeline inicial → **0 erros críticos** nos 4 runs finais (`PIPELINE_BERTOPIC_FOLHA.md`). É o resultado metodológico mais limpo do projeto porque a tarefa é *verificável* (nome bom vs. ruim é inspecionável) — e é a base da analogia (e do contraste) discutidos na Seção 8.6.

**Ajuste de precisão para a apresentação:** a comparação numérica principal não deve ficar em bases de top-N diferentes (0.620 Folha top-10 vs. 0.679 tweets top-20 — ver ressalva da Seção 8.5). A comparação limpa, e onde a inversão de coerência fica evidente, é sempre no **mesmo top-20 para os dois corpora**: BERTopic 0.549 (Folha) vs. 0.679 (tweets); LDA 0.657 (Folha) vs. 0.527 (tweets) — a base já usada no guia de decisão da Seção 8.1.

### 8.5 Nota de verificação e rastreabilidade

Os quatro runs de produção foram reconciliados contra os CSVs brutos (`robustness_topn.csv`, `metrics.csv`, `lda_metrics.csv`) e contra os `bertopic_overrides` do `params.yaml` — todos os números das Seções 5 e 8 batem com a fonte. Duas observações para reprodutibilidade:

1. **O run BERTopic da Folha (`0628_221412`) não emitiu `bertopic_metrics.csv`** (versão anterior do notebook). Seus valores são integralmente reproduzíveis a partir de `bertopic_robustness_topn.csv` (C_v@10=0.62, Diversity=0.892, Sem_Coh=0.667, Exclus=0.542), mas só o run de tweets tem o CSV-resumo consolidado — ao reproduzir a Folha do zero, gerar o `metrics.csv` para fechar o par.
2. **A tabela-resumo da Seção 5 mistura top-N** (Folha em top-10, tweets em top-20) porque o C_v@10 dos tweets sai NaN (bug de bigramas fora do dicionário unigrama, item 8 das limitações). A comparação honesta é sempre na mesma base top-20 (Seção 8.1) — a tabela deve ser lida com essa ressalva.

### 8.6 Próxima direção — assessor de hiperparâmetros via LLM

O protocolo de investigação em 5 camadas (Seção 4) é hoje conduzido manualmente: uma pessoa lê os CSVs de sweep, decide o próximo grid e verifica se a ordem de dependência entre camadas foi respeitada. A evolução natural é usar o LLM — que já provou valor mensurável na nomeação de tópicos (7/29 → 0 erros críticos, Seção 8.4) — como assessor desse processo. Mas nomear um tópico e selecionar hiperparâmetros são tarefas de natureza diferente, e essa diferença é o que decide se a ideia funciona ou reproduz o bug mais caro do projeto (item 11 da Seção 6).

**Por que a analogia com a nomeação não vale diretamente:** nomear um tópico é uma tarefa que o LLM resolve e verifica sozinho — o prompt já contém tudo que é preciso (keywords, documentos representativos) e o resultado é inspecionável linha a linha. Selecionar hiperparâmetros não é: o LLM não tem como computar C_v, Topic Diversity ou o composite score — ele só pode ler os CSVs de um sweep já executado e sinais qualitativos (amostra de tópicos, taxa de outliers) para *propor* o próximo grid. Por isso o papel do LLM aqui é **assessor/orquestrador que estreita o espaço de busca**, nunca um otimizador que decide sozinho. Este é o princípio inegociável do design: *o LLM propõe; o composite score de um sweep real decide.*

**Protocolo de 3 rodadas** (mapeado às camadas já validadas na Seção 4, com checkpoint humano entre cada uma):

| Rodada | O humano roda antes | O assessor lê | O assessor propõe |
|---|---|---|---|
| **1 — Diagnóstico** | pipeline com config default | métricas baseline + amostra de tópicos + taxa de outliers | sintoma dominante (ex.: "outlier 40%, tópicos duplicados em nr=30") + **grade estrutural dirigida** — recortando o grid caro (ex. 180 → ~25 combinações no BERTopic; grade de K no LDA) |
| **2 — Calibração** | o sweep estrutural/grid de K propostos na Rodada 1 | CSV do `sweep_bertopic_grid` (ou `lda_metrics.csv`) | o **vencedor estrutural pelo composite score** e, *só então*, a grade de `reduce_outliers` (estratégia/threshold) e `reduce_topics_nr`/`macro_k` (LDA: grade α×η) |
| **3 — Final + pré-análise** | o run de produção final | `metrics.csv`/`robustness_topn.csv` do run final | confirmação da config final (ancorada no composite de um sweep já executado, nunca em opinião do LLM) + rascunho de pré-análise: achados, pontos de atenção (catch-alls, tópicos a fundir, FREX saturado) |

**Regra dura, travada por design — não por boa vontade do prompt:** se uma rodada mexeu na estrutura (Camada 1: `n_neighbors`/`min_cluster_size`/`cluster_selection_method`), a proposta de `reduce_outliers` (Camada 3) fica bloqueada para a rodada seguinte. É exatamente o erro que gerou o item 11 da Seção 6 (outliers dos tweets calibrados sob a estrutura errada, `nn=10/mcs=8/eom`, quando a produção já usava `nn=15/mcs=30/leaf`) — a diferença é que aqui a regra é codificada no prompt do assessor, não deixada à disciplina manual.

**Arquitetura** (especificada e com plano de implementação TDD pronto — ver referências ao final):

- Módulo `_advisor.py` (notebook-puro, ao lado de `_helpers.py`) com funções de responsabilidade única: `collect_evidence` (lê os CSVs do run mais recente via `resolve_latest_dir`), `build_advisor_prompt` (injeta a definição do composite score, as regras de ordem de camada e o contrato de saída), `call_advisor` (único ponto de I/O externo — API Anthropic/OpenAI configurável, chave sempre por variável de ambiente), `parse_proposal` (separa o bloco YAML estruturado da pré-análise em prosa) e `run_advisor_round` (orquestrador chamado pelo notebook em 1 linha).
- **Saída em dois blocos por rodada:** um YAML `proposal` (`round`, `target_layer`, `params_patch`, `sweep_grid`, `rationale_short`) e uma seção `## Pré-análise` em prosa livre.
- **Validação não-destrutiva por allowlist:** `params_patch` só aceita caminhos conhecidos do `params.yaml` (hiperparâmetros de `bertopic`, `corpora.*.bertopic_overrides`, `lda`, `evaluation`); chave fora do allowlist é rejeitada e sinalizada ao humano, nunca aplicada. `evaluation.param_sweep_macro_k` é explicitamente proibida (chave inerte no projeto — nenhuma função em `_helpers.py` a consome).
- **Ledger em disco** (`llm_advisor_state.json`, no diretório-base do modelo) com auto-detecção da rodada corrente — substitui contagem manual e dá histórico auditável.
- **O assessor nunca escreve no `params.yaml` nem dispara sweeps** — só grava sua própria área de estado (`advisor_round_N_proposal.yaml` + `_report.md`); o humano aplica o patch manualmente. Em caso de resposta malformada, uma tentativa de retry mais estrita roda antes de marcar a rodada como `needs_review`.

O maior ganho esperado não é "escolher o melhor hiperparâmetro" — é reduzir o gargalo real do protocolo: o refit do sweep estrutural (180/108 combinações, Seção 8.3), transformando-o num subconjunto dirigido de ~20–30 combinações por rodada. Especificação completa em `docs/superpowers/specs/2026-07-06-llm-param-selection-design.md`; plano de implementação (TDD, task-by-task) em `docs/superpowers/plans/2026-07-07-llm-param-selection.md`.

---

*Documento gerado em 2026-07-03 a partir dos quatro relatórios de pipeline e dos runs de produção definitivos. O PPTX de resultados parciais (04/06/2026) foi atualizado na mesma data para refletir estes valores. Atualizado em 2026-07-03 com a recalibração de `reduce_outliers` dos tweets (run `tweets_bre2022_20260703_101639`, threshold 0.15→0.05). Seção 8 (Conclusões — síntese, guia de decisão e verificação) adicionada em 2026-07-06. Seção 5 corrigida e Seção 8 expandida (8.4 validação ponto a ponto; 8.6 protocolo detalhado do assessor LLM) em 2026-07-07, após auditoria numérica contra os CSVs brutos e os documentos de spec/plano do assessor.*
