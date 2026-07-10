# Pipeline Híbrido de Modelagem de Tópicos para PT-BR - BERTopic e LDA

---

## 1. Contexto e Motivação

**Problema real escolhido:** o volume de textos em português brasileiro cresce exponencialmente em redes sociais, portais governamentais e mídias jornalísticas, tornando a análise manual inviável. Modelagem de tópicos é a técnica de PLN que extrai temas latentes automaticamente, transformando "ruído" textual em inteligência estratégica.

**Por que é relevante:** existem dois paradigmas dominantes: o probabilístico clássico (LDA, Blei et al. 2003) e o neural semântico (BERTopic, Grootendorst 2022). A literatura recomenda genericamente "LDA para texto longo formal, BERTopic para texto curto informal", mas **raramente quantifica essa fronteira em PT-BR com evidência empírica**. Falta um guia operacional que diga, para cada combinação corpus × modelo, quais ajustes de pré-processamento e hiperparâmetros são necessários para o algoritmo entregar tópicos coerentes. Este trabalho preenche essa lacuna com dois corpora PT-BR contrastantes e um protocolo de avaliação reproduzível.

---

## 2. Problema e Objetivos

**Pergunta de Pesquisa:** Como garantir máxima coerência e interpretabilidade temática em textos curtos e longos em PT-BR, escolhendo entre BERTopic e LDA, e quais ajustes cada algoritmo exige por tipo de corpus?

**O que o sistema resolve:** valida empiricamente quando usar (e quando não usar) cada modelo em 2 datasets e documenta o padrão de modificações que cada algoritmo exige por classe de corpus.

**Objetivo Geral:** Validar empiricamente quando usar (e quando NÃO usar) BERTopic e LDA em 2 datasets, e documentar o padrão de modificações de pré-processamento que cada algoritmo exige para rodar adequadamente em cada classe de corpus.

**Objetivos específicos alcançados:**

1. Mapear o comportamento de BERTopic e LDA em 2 corpora PT-BR contrastantes:
   - **Folha de S. Paulo 2024**, jornalístico longo (~166k artigos brutos; amostra de 5k);
   - **Tweets BR Eleições 2022**, social curto (Zenodo 14834749; 200k brutos → 20k amostrados → **8.811**).
2. Avaliar coerência via métricas automáticas.
3. Garantir nomeação de tópicos via LLM.

---

## 3. Método e Arquitetura

### Pipeline geral (3 módulos)

```
01-preprocessing  →  02-embeddings  →  03-topic-modeling
corpus_limpo.csv     embeddings.npy    BERTopic + LDA + naming LLM
```

Convenções: seed global 42, UTF-8, `post_id` preservado end-to-end, saídas em subdiretórios carimbados (nunca sobrescreve runs), configuração central em `params.yaml`.

### BERTopic

```
docs → qwen3-embedding:8b (4096d, Ollama) → UMAP (5d, cosine, min_dist=0)
     → HDBSCAN (euclidien) → c-TF-IDF + MMR (diversity=0.2)
     → reduce_outliers → update_topics → reduce_topics(25) → update_topics   [4 etapas — ordem obrigatória]
     → macro-temas (Ward sobre embeddings de tópico, macro_k=10)
     → nomeação LLM
```

**Configuração calibrada por corpus** (a config não transfere entre tipos de texto):

| Parâmetro | Folha (texto longo) | Tweets (texto curto) |
|---|---|---|
| `umap.n_neighbors` | **10** | **15** |
| `hdbscan.min_cluster_size` | **8** | **30** |
| `cluster_selection_method` | **eom** | **leaf** (oposto da Folha) |
| `reduce_topics_nr` | 25 (K=24) | 25 (K=24, ótimo coincidiu) |
| `reduce_outliers` | c-tf-idf, threshold=0.15 | c-tf-idf, threshold=0.05 |

Calibração via sweeps sistemáticos: **180 combinações** estruturais (Folha) e **108** (tweets), mais sweeps de estratégia (5 mecanismos de `reduce_outliers`) e de threshold (6 valores). 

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
| K (pico C_v do grid) | **20** (C_v 0.552; plateau 20–30) | **20** (C_v 0.430; pico interior) |
| alpha / eta | symmetric / 0.01 | 0.1 / None |
| Vocabulário final | 17.303 palavras | 2.617 palavras |

Calibração com investigação de grid de K por C_v e grid α×η, por corpus.

### Nomeação de tópicos via LLM

`gemma2:2b-instruct-q4_K_M` local (Ollama), modelo lido de `params.yaml > llm.model`. Prompt PT-BR com: 50 keywords por tópico, **3 documentos representativos** (centróide do cluster no BERTopic; maior probabilidade θ no LDA), few-shot com diacríticos, regra "TEMA GERAL" anti-over-specification, **anti-redundância acumulativa** (nomes já atribuídos entram no prompt seguinte; maiores tópicos nomeados primeiro) e deduplicação pós-geração.

### Métricas de avaliação

Todas implementadas em `notebooks/_helpers.py`.

| Métrica | O que mede | Usada em |
|---|---|---|
| **C_v** (Röder et al. 2015) | Coerência via co-ocorrência das top keywords (gensim `CoherenceModel`) | LDA (seleção de K) + BERTopic — mesma amostra de 5k docs, seed=42, comparável entre os dois |
| **Topic Diversity** (Dieng et al. 2020) | Fração de keywords únicas no agregado dos tópicos | LDA + BERTopic |
| **Exclusividade (c-TF-IDF)** | Concentração da massa de score de cada keyword num único tópico (matriz completa; no LDA, aplicada à matriz φ, mesma escala) | LDA + BERTopic |
| **Coerência Semântica** | Similaridade cosseno média entre embeddings das top keywords (`qwen3-embedding:0.6b`, modelo leve dedicado) | BERTopic |
| **FREX** (Airoldi & Bischof 2016) | Média harmônica frequência × exclusividade | LDA + BERTopic — ⚠ não reportado: saturado (~0.98 constante em todo top-N), bug em `compute_frex_score` pendente de auditoria |
| **Estabilidade (Jaccard)** | Jaccard médio entre tópicos do mesmo modelo em seeds distintos | LDA + BERTopic — desativada em produção (`stability_seeds=[42]`, single-seed) |
| **Perplexidade** | Mede o quão "surpreso" o modelo fica com as palavras do próprio corpus de treino: quanto menor, melhor o LDA explica o vocabulário observado. Calculada **in-sample** (sobre os mesmos docs do treino, não um conjunto separado): é "perplexidade de treino", não uma medida de generalização a documentos novos | LDA |

---

## 4. Protocolo de Investigação — Sweeps e Grid Searches

Cada valor da configuração final é resultado de uma varredura sistemática, pontuada por um **composite score multi-objetivo**, com resultados persistidos em CSV e sweeps controlados por flags no `params.yaml` (desligados por padrão após a calibração, para que o "Run All" de produção seja barato). Essa disciplina permite repetir o protocolo em um novo corpus e chegar a uma configuração defensável.

### 4.1 BERTopic — investigação em 5 camadas

A ordem das camadas é deliberada: **estrutura → granularidade → outliers → macro-temas → robustez de métricas**. Cada camada isola um fator e congela os anteriores, evitando que efeitos se confundam.

#### Camada 1 — Sweep estrutural UMAP/HDBSCAN (`sweep_bertopic_grid`)

É o sweep mais caro: cada combinação exige um refit completo (UMAP + HDBSCAN + c-TF-IDF). Rodou com `reduce_outliers="off"` para medir o efeito puramente estrutural, sem o pós-processamento mascarar diferenças.

| | Folha | Tweets |
|---|---|---|
| Grid | `n_neighbors` {10,15,20} × `mcs` {8,15,25,30,35,40} × `csm` {leaf,eom} × `reduce_nr` {10..30} | idem + `min_samples` {null,5,15} |
| Volume | **180 combinações** | **108 refits** × 5 `reduce_nr` = **540 linhas** |
| Vencedor (composite) | `nn=10, mcs=8, eom, nr=25` → **0.843** | `nn=15, mcs=30, leaf` → **0.841** |

Os vencedores são opostos. Para a Folha (texto longo, editorias bem definidas), EOM com clusters pequenos preserva as "ilhas semânticas" finas; para tweets (texto curto e repetitivo, hashtags virais), LEAF com clusters grandes captura melhor as ilhas densas e numerosas. É a evidência empírica de que a config estrutural não transfere entre tipos de texto.

EOM (Excess of Mass): É o método padrão. Ele tem a tendência de criar um ou dois tópicos/clusters muito grandes e dominantes, acompanhados por vários tópicos menores e específicos. É ideal para análises onde você deseja focar nos temas principais e mais abrangentes do seu conjunto de dados.

Leaf (Folha): Tenta criar clusters mais equilibrados e com tamanhos parecidos. Esse método é excelente se você quiser evitar grandes grupos generalistas, pois força o modelo a identificar subtemas e tópicos menores e mais focados.

**Lição metodológica importante:** a média global do grid enganava. Na Folha, LEAF vencia na média agregada (puxada pelos `mcs` grandes), mas no **ponto de operação** (mcs=8/nr=25) o EOM domina em C_v (+0.039), Diversity (+0.025) e outliers (−7.6pp), de forma consistente nos 3 valores de `n_neighbors`. A decisão foi tomada no regime de operação, não na média.

#### Camada 2 — Granularidade (`reduce_topics_nr`)

Varrida sem custo adicional dentro do grid (é pós-processamento, sem refit): valores 10–30 sobre cada fit estrutural. Critério: melhor equilíbrio C_v + Diversity na faixa K∈[20,30], com validação qualitativa:

- **nr=30** deixava tópicos duplicados na Folha (T10 "política de desmatamento" vs T24 "dados INPE", mesmo tema em ângulos político/técnico);
- **nr=10** (K=9) tinha as melhores métricas absolutas, mas é grosseiro demais para análise de dissertação ("política", "esporte" e "economia" virariam blocos sem distinção analítica);
- **nr=25 (K=24)** venceu nos dois corpora, coincidência de critério, não de granularidade real (K=24 para 8,8k tweets é proporcionalmente muito mais fino que K=24 para os artigos da Folha).

#### Camada 3 — Pós-processamento de outliers (2 sweeps encadeados)

O HDBSCAN deixa 26–42% dos documentos sem tópico (id=−1). O `reduce_outliers` reatribui parte deles, e foi calibrado em duas etapas:

1. **Sweep de estratégias** (`sweep_outlier_strategies`): as 5 estratégias (`off`, `c-tf-idf`, `embeddings`, `probabilities`, `distributions`) com threshold=0, cada uma aplicada a um **deepcopy do mesmo modelo base**: isola o mecanismo de decisão sem pagar refit. Achado (idêntico nos 2 corpora): threshold=0 derruba C_v ~15% em todas (reatribuição forçada contamina o c-TF-IDF com docs ambíguos), e **`c-tf-idf` é o melhor mecanismo**: decidir pela similaridade vocabular doc↔tópico é mais estável que distância no espaço 4096d.
2. **Sweep de threshold** (`sweep_outlier_threshold`): com a estratégia fixa, varre a similaridade mínima {0, 0.05, 0.10, 0.15, 0.20, 0.30}. Na Folha, **0.15** venceu no composite (0.776 vs 0.762 do 0.20): é o ponto de trade-off, pois 0.20/0.30 são estatisticamente equivalentes a não fazer nada, e 0.15 recupera +5.4pp de cobertura com Diversity superior.


#### Camada 4 — Macro-temas (`macro_k` sweep)

Clustering hierárquico Ward sobre os **embeddings dos tópicos** (centróides ponderados por c-TF-IDF) cria um segundo nível de granularidade para apresentação. O sweep varreu `macro_k` de 4 a 12, avaliando o **equilíbrio da distribuição de subtemas** (tamanho do maior grupo, número de singletons), não uma métrica automática, mas inspeção estruturada da distribuição:

| macro_k (Folha) | Distribuição | Avaliação |
|---|---|---|
| 4–6 | [12, ...] | 1 grupo domina com 12 subtópicos |
| **10** | **[9,3,2,2,2,2,1,1,1,1]** | escolhido: 9 macros bem individualizados + 1 catch-all |
| 12 | [8,3,2,...] com 6 singletons | fragmentação excessiva |


#### Camada 5 — Robustez por top-N

As métricas foram recomputadas variando o número de keywords avaliadas (top-10 a top-100), gerando `bertopic_robustness_topn.csv`. Definiu **C_v @ top-10** como o valor a reportar (padrão Röder et al. 2015, comparável com a literatura).

### 4.2 LDA — grid searches em 2 estágios

O LDA tem menos knobs (K, α, η), e todos foram resolvidos por grid search **por corpus** (não precisa de mecanismo de override: os grids rodam nas células do próprio notebook, com cache):

#### Estágio 1 — Grid de K por C_v (`grid_search_k`)

K ∈ {3, 5, 7, 8, 10, 12, 15, 20, 25, 30}, `passes=20`, seed=42. Resultado cacheado em `lda_metrics.csv` no diretório-base. \(C_{v}\) mede se as palavras "fazem sentido em virem juntas", trazendo o nível de interpretabilidade humana dos tópicos gerados.

| | Folha | Tweets |
|---|---|---|
| Pico C_v | **K=20** (0.552) | **K=20** (0.430) |
| Leitura | plateau K=20–30 (0.543–0.552) confirma robustez; ~2 subtópicos por editoria | pico **interior** (cai em 25 e 30), contrariou a expectativa de K menor para corpus mono-evento; a polarização gera múltiplos sub-discursos (STF, orçamento secreto, caminhoneiros, Capes...) |

#### Estágio 2 — Grid alpha × eta (`grid_search_alpha_eta`)

Com K=20 fixo: 5 alphas {symmetric, asymmetric, 0.01, 0.1, 0.5} × 3 etas {None, 0.01, 0.1} = 15 combinações, `passes=10` (estimativa rápida para comparação relativa; o treino final usa 20). Cache em `lda_alpha_eta_grid.csv`.

| | Folha | Tweets |
|---|---|---|
| Vencedor | `alpha=symmetric, eta=0.01` (C_v 0.5101) | `alpha=0.1, eta=None` (C_v 0.3883) |
| Padrão | `eta=0.01` domina o top-3: prior esparso força vocabulário exclusivo por tópico (correto para editorias com léxico próprio), ao custo de +15–25% de perplexidade, trade-off aceito porque C_v mede interpretabilidade | vencedores diferentes da Folha, mais uma evidência de que a calibração é por corpus |

**Análise de alavancas:** o grid α×η é refinamento marginal: o range de C_v dentro dele é 0.013 (2,6%), enquanto a escolha de K move 0.182 (K=3 → K=20). O K é a alavanca dominante; quando bem calibrado, a estrutura de tópicos é robusta ao prior. Por isso o protocolo investe o custo computacional no grid de K (`passes=20`) e economiza no de priors (`passes=10`).

Alfa (α) e Eta (η) são hiperparâmetros que controlam a probabilidade e a densidade dos tópicos:
1. Alfa (α) - Distribuição Documento-Tópico
Controla a mistura de tópicos dentro de cada documento.
2. Eta (η) - Distribuição Tópico-Palavra
Controla a distribuição das palavras dentro de cada tópico. 

### 4.3 O que mais compõe o "padrão ouro" do protocolo

Além dos sweeps, um conjunto de garantias transversais sustenta a comparabilidade e a reprodutibilidade:

1. **Mesma base de C_v entre modelos:** LDA e BERTopic calculam coerência sobre **os mesmos 5.000 documentos** (índices idênticos via `np.random.RandomState(42)` com o mesmo `len(docs)`), as C_v são diretamente comparáveis mesmo com volumes de treino distintos.
2. **Mesma implementação de exclusividade:** o LDA usava uma exclusividade binária não comparável; foi corrigido na auditoria para `compute_exclusivity_ctfidf` aplicada à matriz φ completa, mesma escala do BERTopic (na Folha; nos tweets a unificação ficou pendente).
3. **Mesmo pipeline de nomeação:** LLM, prompt, few-shot, anti-redundância e deduplicação idênticos nos dois modelos: só muda a fonte dos documentos representativos (centróide de embeddings vs. maior θ).
4. **Revisão independente com recomputação:** todas as tabelas de sweep foram recomputadas a partir dos CSVs brutos; isso pegou uma tabela não reproduzível e inverteu uma decisão de configuração (leaf→eom na Folha).
5. **Caches e rastreabilidade:** grids cacheados em CSV no diretório-base (pulam refit em re-runs); cada run registra a versão exata do corpus e dos embeddings usados; sweeps desligados por padrão no `params.yaml` após calibração.

### 4.4 Receita resultante por tipo de dataset

O produto final da investigação, o padrão de ajustes que a pergunta de pesquisa pedia:

| Decisão | Texto longo formal (Folha) | Texto curto social (Tweets) |
|---|---|---|
| HDBSCAN | **eom + mcs pequeno (8)**: preserva ilhas finas | **leaf + mcs grande (30)**: ilhas densas e numerosas |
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


### Principais achados

1. **A configuração estrutural não transfere entre tipos de texto.** Para texto longo jornalístico, EOM com clusters pequenos (mcs=8) vence; para tweets, LEAF com clusters grandes (mcs=30) domina, o oposto. Nos tweets, a calibração específica melhorou C_v em **+0.05 a +0.12** em todos os top-N vs. herdar a config da Folha.
2. **Triangulação metodológica na Folha:** LDA (C_v 0.657) e BERTopic (0.620) convergem em coerência e em temas (política, covid, desmatamento, copa, economia...), fortalecendo a validade. A validação contra as 10 editorias (ground truth) mostrou 9 de 10 macro-temas coerentes.
3. **Trade-off estrutural LDA × BERTopic:** LDA atribui 100% dos documentos (distribuição θ suave, distribuição equilibrada de 3,0%–8,3% por tópico nos tweets); BERTopic entrega tópicos mais exclusivos e diversos, ao custo de outliers, reduzido a 21.7% na Folha e **16.5% nos tweets** após a recalibração do `reduce_outliers`.
4. **Texto curto favorece o BERTopic em coerência relativa** (C_v tweets 0.679 > Folha 0.549 no mesmo top-20), enquanto **no LDA a relação se inverte** (Folha 0.657 > tweets 0.527): o BoW se beneficia do vocabulário jornalístico rico; hashtags/gírias favorecem embeddings.

## 6. Conclusões — Síntese e Guia de Decisão

Esta seção fecha a pergunta de pesquisa com o guia operacional que o objetivo pedia, sintetizando os quatro runs de produção e o protocolo.

### 6.1 Quando usar (e quando NÃO usar) cada modelo

A evidência decisiva é a **inversão da coerência na mesma base (top-20)**: em texto longo, LDA (0.657) supera BERTopic (0.549); em texto curto, BERTopic (0.679) supera LDA (0.527). A relação se inverte com a classe de corpus: não é preferência de ferramenta, é propriedade do dado.

| Classe de corpus | Modelo recomendado | Quando NÃO usar o outro | Evidência |
|---|---|---|---|
| **Texto longo, formal, léxico de editoria** (Folha) | **LDA como default**, BERTopic como complemento semântico | Não pague o custo do BERTopic só por coerência: ele não supera o LDA aqui (0.620 vs 0.657) | LDA: C_v 0.657, 100% de cobertura, K por grid cacheado (~13 min só na 1ª vez), θ rastreável por doc. BERTopic agrega exclusividade (0.542 vs 0.457), diversidade (0.892 vs 0.770) e macro-temas semânticos |
| **Texto curto, informal, hashtags/gírias** (Tweets) | **BERTopic**, LDA só como baseline rastreável | Não confie no LDA para coerência máxima em texto curto: o BoW esparso limita (0.527) | BERTopic: C_v 0.679, diversidade 0.929 (vs 0.71), outlier como sinal (16.5%). LDA continua útil por cobrir 100% e ser auditável |

Na Folha, os dois modelos **convergem** em temas e coerência (triangulação que valida a metodologia); nos tweets, **divergem em qualidade** (o que valida a escolha do modelo). A escolha dos dois corpora é o que torna o resultado generalizável para "texto longo formal" vs. "texto curto social".

### 6.2 O padrão de pré-processamento: cada algoritmo carrega o ônus em uma camada distinta

Este é o produto central do objetivo "documentar o padrão de modificações que cada algoritmo exige". O achado, mais nítido do que "cada corpus é diferente":

- **LDA carrega o ônus na camada de texto/vocabulário.** Em texto longo ele *exige* normalização linguística pesada (lematização spaCy, `filter_extremes`, stopwords iterativas, `html.unescape`) e responde a ela (o fix de entidades HTML sozinho moveu C_v 0.618→0.657, +6.3%). Em texto curto a mesma receita **atrapalha**: lematizar distorce gírias/hashtags, e o filtro de stopwords custom *nem alcança* o BoW do gensim (daí os resíduos `seta`, `the`, `tar`). O LDA precisa de muito pré-processamento onde funciona e não consegue aplicar o que precisaria onde é fraco.
- **BERTopic carrega o ônus na camada estrutural/de clustering, não no texto.** O embedding absorve a semântica, então o texto entra quase cru (tweets: `message` limpo, sem lematização; Folha: `text_lemma`+emojis). O que ele exige calibrar são hiperparâmetros de estrutura. É aí que está a segunda evidência central: **`eom`+mcs=8 (Folha) vs `leaf`+mcs=30 (tweets), literalmente opostos**, mais a dependência `reduce_outliers`↔estrutura que custou a recalibração 0.15→0.05.

Podemos dizer que o LDA demanda engenharia de vocabulário e degrada quando o corpus não a permite; o BERTopic demanda engenharia de clustering e é robusto ao pré-processamento textual; a configuração estrutural é que não transfere entre classes de corpus.

### 6.3 Trade-off operacional (custo, rastreabilidade, supervisão)

- **BERTopic é mais caro, mas o custo não está na limpeza de texto** (essa é barata): está em **computar embeddings 4096d + o sweep estrutural com refit** (180 combinações na Folha, 108 nos tweets). O LDA cacheia o grid de K; o BERTopic paga um refit completo por combinação. Essa é a assimetria de tempo real.
- **LDA vence em velocidade de investigação de K e em rastreabilidade** (grid cacheado; θ suave por documento; 100% de cobertura auditável). É o modelo para quem precisa de resultado defensável e reproduzível linha a linha.
- **BERTopic vence em ser totalmente não supervisionado e em tratar outliers como sinal** (documento genuinamente sem tópico não é forçado a um), com o `reduce_outliers` funcionando como dial cobertura↔pureza.
- **Nomeação via LLM é o resultado metodológico mais limpo** justamente porque é uma tarefa *verificável* (nome bom vs. ruim é inspecionável).

### 6.4 Validação ponto a ponto das conclusões 

- ✅ **"A Folha rodou bem em BERTopic e em LDA"**: o ponto mais forte é que os dois modelos **convergem** (triangulação: C_v 0.620 e 0.657, mesmos temas principais: política, covid, desmatamento, copa, economia).
- ✅ **"Nos tweets, o BERTopic rodou bem e o LDA teve resultado considerável"**, C_v 0.679 (BERTopic) vs. 0.527 (LDA) no mesmo top-20. "Considerável" é o termo correto: não é um resultado descartável, mas é claramente inferior ao BERTopic no mesmo corpus.
- ✅ **"O BERTopic demora muito mais no pré-processamento e no grid search"**: o custo não está na limpeza de texto (essa etapa é barata para o BERTopic); está em **computar embeddings 4096d e no refit por combinação do sweep estrutural** (180 combinações na Folha, 108 nos tweets). O LDA cacheia o grid de K (`lda_metrics.csv`); o BERTopic paga um refit completo a cada combinação testada. É aí que mora a assimetria real de tempo.
- ✅ **"BERTopic ganha por ter os outliers e com o modelo não supervisionado para clusterizar"**: o outlier é *feature*, não defeito (um documento genuinamente sem tópico não é forçado a um), e o `reduce_outliers` funciona como estátistica cobertura↔pureza.
- ✅ **"O LDA ganha em velocidade para investigar K e em rastreabilidade"**: grid de K cacheado (~13 min só na primeira vez), distribuição θ suave e auditável por documento, 100% de cobertura.
- ✅ **"A nomeação via LLM funcionou bem"**: 7/29 erros (24%) no pipeline inicial → **0 erros críticos** nos 4 runs finais. É o resultado metodológico mais limpo do projeto porque a tarefa é *verificável* (nome bom vs. ruim é inspecionável).


### 6.5 Próxima direção - assessor de hiperparâmetros via LLM

O protocolo de investigação em 5 camadas (Seção 4) é hoje conduzido manualmente: uma pessoa lê os CSVs de sweep, decide o próximo grid e verifica se a ordem de dependência entre camadas foi respeitada. A evolução natural é usar o LLM, que já provou valor mensurável na nomeação de tópicos (7/29 → 0 erros críticos), como assessor desse processo. Mas nomear um tópico e selecionar hiperparâmetros são tarefas de natureza diferente, e essa diferença é o que decide se a ideia funciona ou reproduz o bug mais caro do projeto.

**Por que a analogia com a nomeação não vale diretamente:** nomear um tópico é uma tarefa que o LLM resolve e verifica sozinho: o prompt já contém tudo que é preciso (keywords, documentos representativos) e o resultado é inspecionável linha a linha. Selecionar hiperparâmetros não é: o LLM não tem como computar C_v, Topic Diversity ou o composite score. Ele só pode ler os CSVs de um sweep já executado e sinais qualitativos (amostra de tópicos, taxa de outliers) para *propor* o próximo grid. Por isso o papel do LLM aqui seria de **assessor/orquestrador que estreita o espaço de busca**, nunca um otimizador que decide sozinho. Este é o princípio inegociável do design: *o LLM propõe; o composite score de um sweep real decide.*

**Protocolo de 3 rodadas** (mapeado às camadas já validadas na Seção 4, com checkpoint humano entre cada uma):

| Rodada | O humano roda antes | O assessor lê | O assessor propõe |
|---|---|---|---|
| **1 — Diagnóstico** | pipeline com config default | métricas baseline + amostra de tópicos + taxa de outliers | sintoma dominante (ex.: "outlier 40%, tópicos duplicados em nr=30") + **grade estrutural dirigida**: recortando o grid caro (ex. 180 → ~25 combinações no BERTopic; grade de K no LDA) |
| **2 — Calibração** | o sweep estrutural/grid de K propostos na Rodada 1 | CSV do `sweep_bertopic_grid` (ou `lda_metrics.csv`) | o **vencedor estrutural pelo composite score** e, *só então*, a grade de `reduce_outliers` (estratégia/threshold) e `reduce_topics_nr`/`macro_k` (LDA: grade α×η) |
| **3 — Final + pré-análise** | o run de produção final | `metrics.csv`/`robustness_topn.csv` do run final | confirmação da config final (ancorada no composite de um sweep já executado, nunca em opinião do LLM) + rascunho de pré-análise: achados, pontos de atenção (catch-alls, tópicos a fundir, FREX saturado) |


