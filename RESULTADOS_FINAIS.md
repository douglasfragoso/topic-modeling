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

A validação foi **externa**: cruzamento macro × editorias originais da Folha (ground truth) — 9 de 10 macros coerentes; o catch-all ("cotidiano e política BR") foi documentado como ressalva estrutural, com `macro_k=7` como alternativa. Nos tweets, o mesmo procedimento revelou o análogo (Macro 9 com 7 subtópicos, 30% do corpus).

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
| Macro 9 com 7 subtópicos (30% do corpus) | Tweets BERTopic | Mesmo fenômeno catch-all da Folha |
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

*Documento gerado em 2026-07-03 a partir dos quatro relatórios de pipeline e dos runs de produção definitivos. O PPTX de resultados parciais (04/06/2026) foi atualizado na mesma data para refletir estes valores. Atualizado em 2026-07-03 (mesmo dia) com o resultado da recalibração de `reduce_outliers` dos tweets (run `tweets_bre2022_20260703_101639`, threshold 0.15→0.05).*
