# Modelagem de Tópicos para Português Brasileiro — BERTopic e LDA

Framework didático e reproduzível de **modelagem de tópicos** para corpora em **português brasileiro**, construído como artefato da dissertação de mestrado do **PPGEC/UPE**. Combina embeddings semânticos densos, modelagem probabilística clássica e LLM local para responder, sobre qualquer corpus textual:

- **Sobre o que falam?** → Modelagem de tópicos (BERTopic, LDA), com nomeação automática de tópicos via LLM

O artefato primário são **notebooks Jupyter didáticos**. O framework é *corpus-agnostic*: para analisar um novo corpus basta declarar uma entrada em `params.yaml` e fornecer um CSV em `data/raw/` — toda a pipeline downstream funciona sem alterações de código.

> **Resultados consolidados:** ver [`RESULTADOS_FINAIS.md`](RESULTADOS_FINAIS.md) (relatório completo: contexto, método, protocolo de sweeps, métricas, desafios e limitações) e a documentação detalhada de cada pipeline em `03-topic-modeling/notebooks/{bertopic,lda}/PIPELINE_*.md`.

---

## Quick Start

### 1. Ambiente Python

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download pt_core_news_lg   # lematização PT-BR (LDA)
```

> **Atenção:** `requirements.txt` fixa `scikit-learn==1.5.2`. Não suba para ≥1.6 sem atualizar `umap-learn`/`hdbscan` juntos — versões novas do sklearn removeram `force_all_finite`, que essas libs ainda usam, e quebram o `BERTopic.fit_transform()`.

### 2. Ollama (embeddings + nomeação de tópicos)

```powershell
ollama pull qwen3-embedding:8b            # vetorização de documentos (4096d nativo)
ollama pull qwen3-embedding:0.6b          # métrica de coerência semântica (leve, só p/ keywords)
ollama pull gemma2:2b-instruct-q4_K_M     # nomeação de tópicos via LLM (= params.yaml > llm.model)
ollama serve                              # deixar em background
```

> O modelo de nomeação vem de `03-topic-modeling/configs/params.yaml > llm.model`. Se trocar de modelo, baixe-o no Ollama (`ollama pull <modelo>`) e ajuste o `params.yaml` — os notebooks leem dali, não há nome de modelo hardcoded.

### 3. Executar o pipeline completo

O pipeline é **linear**: preprocessing → embeddings → topic modeling. A transferência entre módulos é **automática (latest-wins)**: cada módulo grava num subdiretório carimbado `data/output/<corpus>/<corpus>_<AAAAMMDD_HHMMSS>/`, e o módulo seguinte resolve a versão mais recente sozinho via `resolve_latest_dir()` — **não há cópia manual de arquivos**.

#### Corpora do projeto

| Corpus ID | Arquivo bruto | Descrição |
|---|---|---|
| `folha` | `01-preprocessing/data/raw/folha/articles.csv` | Folha de S. Paulo (PT-BR, jornalístico longo — ~166k artigos brutos, amostra de 5k) |
| `tweets_bre2022` | `01-preprocessing/data/raw/tweets_bre2022/tweets_bre2022.csv` | Tweets Eleições BR 2022 (PT-BR, curto — 200k brutos, 8.811 após filtros) |

#### Passos

1. **Pré-processamento** — abra `01-preprocessing/notebooks/01_preprocessing.ipynb`, ajuste `CORPUS = "<corpus>"` e rode do início ao fim. Gera `corpus_limpo.csv` versionado.
2. **Embeddings** — abra `02-embeddings/notebooks/02_embeddings.ipynb`, ajuste `CORPUS` e rode (requer `ollama serve`). Gera `embeddings_qwen3-embedding_8b_4096d.npy` versionado, resolvendo o corpus mais recente do passo 1 automaticamente.
3. **Topic modeling** — escolha o notebook do corpus/modelo, ajuste `CORPUS_ID` na primeira célula e rode do início ao fim:

| Modelo | Folha | Tweets BR 2022 |
|---|---|---|
| **BERTopic** | `bertopic/01_bertopic_folha.ipynb` | `bertopic/01_bertopic_tweets_bre2022.ipynb` |
| **LDA** | `lda/02_lda_folha.ipynb` | `lda/02_lda_tweets_bre2022.ipynb` |

Cada run do módulo 03 imprime a `Versão do corpus` e a `Versão dos embeddings` usadas (rastreabilidade), e grava as saídas em `03-topic-modeling/data/output/<corpus>/<modelo>/<corpus>_<stamp>/` — **runs anteriores nunca são sobrescritos**.

---

## Contexto de pesquisa

Investigação comparativa conduzida no PPGEC/UPE para validar empiricamente **quando usar (e quando não usar) BERTopic e LDA** em cada classe de corpus PT-BR, e documentar os ajustes de pré-processamento e hiperparâmetros que cada algoritmo exige.

**Pergunta central:** como garantir máxima coerência e interpretabilidade temática em textos curtos e longos em PT-BR, escolhendo entre BERTopic e LDA, e quais ajustes cada algoritmo exige por tipo de corpus?

**2 corpora com variação sistemática de registro e tamanho de documento:**

| Corpus | Registro | Docs (final) | Tokens/doc |
|---|---|---|---|
| folha (Folha de São Paulo 2024) | Formal/jornalístico | ~5k (amostra) | ~376 (lematizado) |
| tweets_bre2022 (Eleições BR 2022) | Informal/social | 8.811 | ~23 (mediana 19) |

**Achados principais** (detalhes em [`RESULTADOS_FINAIS.md`](RESULTADOS_FINAIS.md)):

- A configuração estrutural do BERTopic **não transfere entre tipos de texto**: texto longo pede `eom` + clusters pequenos (mcs=8); tweets pedem `leaf` + clusters grandes (mcs=30) — o oposto. Cada corpus foi calibrado por sweep próprio.
- Na Folha, LDA (C_v 0.657) e BERTopic (0.620) **convergem** — triangulação metodológica valida os temas contra as 10 editorias do jornal (ground truth).
- LDA cobre 100% dos documentos (θ probabilístico); BERTopic entrega tópicos mais exclusivos e diversos ao custo de outliers (21.7% Folha, 16.5% tweets após recalibração do `reduce_outliers`).

### Guia de decisão — quando usar cada modelo

A coerência **se inverte com a classe de corpus** (mesma base top-20): texto longo → LDA (0.657) > BERTopic (0.549); texto curto → BERTopic (0.679) > LDA (0.527).

| Classe de corpus | Recomendado | Por quê |
|---|---|---|
| **Longo, formal** (notícias) | **LDA** (BERTopic como complemento semântico) | LDA vence em coerência, cobre 100%, K por grid cacheado e é rastreável (θ por doc); BERTopic agrega exclusividade/diversidade/macro-temas |
| **Curto, social** (tweets) | **BERTopic** (LDA como baseline rastreável) | BERTopic vence em coerência e diversidade e trata outliers como sinal; o BoW esparso limita o LDA |

**Padrão de pré-processamento (o ônus vive em camadas distintas):** o **LDA** carrega o ônus na **camada de vocabulário** (lematização, `filter_extremes`, stopwords, `html.unescape`) — exige normalização pesada onde funciona e degrada onde não pode aplicá-la (lematizar tweets distorce gírias/hashtags); o **BERTopic** carrega o ônus na **camada estrutural/de clustering** (`eom`/`leaf`, `mcs`, `n_neighbors`, threshold de outliers) e é robusto ao texto quase cru. A configuração estrutural é o que não transfere entre classes de corpus. Custo: o do BERTopic não está na limpeza de texto, mas em computar embeddings 4096d + o sweep estrutural com refit.

---

## 0. Resumo dos pipelines

O framework é composto por três módulos (`01-preprocessing`, `02-embeddings`, `03-topic-modeling`) em cadeia linear. Cada módulo consome a saída do anterior e produz um artefato **versionado** em disco, de modo que qualquer etapa pode ser re-executada isoladamente sem refazer as anteriores.

### 0.1 Pré-Processamento (`01-preprocessing/`)

Sete estágios: (i) **Ingestão** — CSVs brutos lidos em UTF-8 com o separador declarado em `params.yaml`, *schema* normalizado via `rename`/`drop`/`add_constants`; (ii) **Deduplicação** — documentos vazios e duplicatas exatas descartados; (iii) **Limpeza Textual** — *emojis* Unicode convertidos em *tokens* semânticos legíveis (`❤️` → `coração_vermelho`), caracteres repetidos colapsados via *regex* `(.)\1{2,}`, entidades HTML decodificadas (`html.unescape`), *whitespace* normalizado — preservando URLs, *hashtags* e menções como sinal temático; (iv) **Filtro de Idioma** — `langdetect` (em docs com ≥ 5 palavras) retém apenas PT; (v) **Filtro de Comprimento** — remove docs abaixo de `min_chars`/`min_words`; (vi) **Atribuição de Identificador** — `post_id` único, chave de cruzamento *end-to-end*; (vii) **Exportação** — `corpus_limpo.csv` em UTF-8 num subdiretório carimbado, com gráficos diagnósticos.

```
    +--------------------+
    | data/raw/<corpus>/ |
    |       *.csv        |
    +---------+----------+
              |
              v
    +-------------------------------------+
    | (i) Carga                           |
    |     read_csv + rename + drop +      |
    |     add_constants                   |
    +-------------------------------------+
              |
              v
    +-------------------------------------+
    | (ii) Dedup                          |
    |     dropna + drop_duplicates        |
    +-------------------------------------+
              |
              v
    +-------------------------------------+
    | (iii) Limpeza de texto              |
    |     demojize Unicode -> token       |
    |     html.unescape                   |
    |     regex (.)\1{2,} -> $1$1         |
    |     normaliza whitespace            |
    +-------------------------------------+
              |
              v
    +-------------------------------------+    +-------------+
    | (iv) Filtro de idioma               |--->| descartados |
    |     langdetect (>= 5 palavras)      |    +-------------+
    +-------------------------------------+
              |
              v
    +-------------------------------------+    +-------------+
    | (v) Filtro de comprimento           |--->| descartados |
    |     min_chars AND min_words         |    +-------------+
    +-------------------------------------+
              |
              v
    +-------------------------------------+
    | (vi) post_id unico                  |
    |     preserva id_column ou gera      |
    +-------------------------------------+
              |
              v
    +-------------------------------------+
    | (vii) Export UTF-8                  |
    +---------+---------------------------+
              |
              v
    +-------------------------------------+
    | data/output/<corpus>/<stamp>/       |
    |    corpus_limpo.csv                 |
    +-------------------------------------+
```

### 0.2 Embeddings (`02-embeddings/`)

Quatro estágios: (i) **Verificação de Cache** — procura `.npy` pré-existente com nomenclatura e *shape* esperados; (ii) **Computação Assíncrona** — requisições paralelas (`asyncio.Semaphore(5)`) ao endpoint `/api/embeddings` do Ollama local, com o modelo multilíngue `qwen3-embedding:8b` (4096 dimensões nativas); (iii) **Normalização L2** por vetor — similaridade *cosine* vira produto escalar downstream; (iv) **Persistência e Validação** — *array* NumPy `(n_docs, 4096)` `float32` gravado em disco e submetido a *sanity checks* (sem `NaN`/`Inf`, normas ≈ 1.0).

```
    +----------------------+
    | corpus_limpo.csv     |
    | (versao mais recente |
    |  do 01, auto)        |
    +----------+-----------+
               |
               v
    +------------------------------------+
    | (i) Cache embeddings_*.npy existe  |
    | e shape (n_docs, 4096) confere?    |
    +-----+---------------------------+--+
          |                           |
         sim                         nao
          |                           |
          v                           v
    +-----------+    +------------------------------+
    | np.load() |    | (ii) Async batch (sem = 5)   |
    +-----+-----+    | POST /api/embeddings         |
          |          | (Ollama qwen3-embedding:8b)  |
          |          +---------------+--------------+
          |                          |
          |                          v
          |          +------------------------------+
          |          | (iii) L2 normalize por doc   |
          |          | np.stack -> dtype float32    |
          |          +---------------+--------------+
          |                          |
          |                          v
          |          +------------------------------+
          |          | np.save(.npy)                |
          |          +---------------+--------------+
          |                          |
          +------------+-------------+
                       v
    +-------------------------------------+
    | (iv) Sanity checks                  |
    | - sem NaN / Inf                     |
    | - shape (n_docs, 4096)              |
    | - normas ~ 1.0                      |
    +-------------------------------------+
                       |
                       v
    +-------------------------------------+
    | data/output/<corpus>/<stamp>/       |
    |   embeddings_qwen3-embedding_8b_    |
    |   4096d.npy                         |
    +-------------------------------------+
```

### 0.3 Modelagem de Tópicos — BERTopic (`03-topic-modeling/`)

Cinco estágios: (i) **Carregamento** do corpus (`load_corpus()`) e dos embeddings mais recentes do 01/02; (ii) **Redução Dimensional** — UMAP projeta 4096d → 5d com métrica *cosine*; (iii) **Clusterização por Densidade** — HDBSCAN identifica agrupamentos sem K pré-fixado, marcando docs esparsos como *outliers* (`-1`); (iv) **Representação** — c-TF-IDF calcula a relevância distintiva de cada *token* por cluster e o MMR diversifica as keywords; (v) **Pós-processamento em 4 etapas** na ordem obrigatória `reduce_outliers → update_topics → reduce_topics → update_topics`, seguido de macro-temas (Ward) e nomeação LLM.

A configuração estrutural é **calibrada por corpus** (via `bertopic_overrides` no `params.yaml`):

| Parâmetro | Folha (longo) | Tweets (curto) |
|---|---|---|
| `umap.n_neighbors` | 10 | 15 |
| `hdbscan.min_cluster_size` | 8 | 30 |
| `cluster_selection_method` | eom | leaf |
| `reduce_topics_nr` | 25 (K=24) | 25 (K=24) |
| `reduce_outliers` | c-tf-idf / 0.15 | c-tf-idf / 0.05 |

### 0.4 Modelagem de Tópicos — LDA (`03-topic-modeling/`)

Cinco estágios: (i) **Lematização** via spaCy `pt_core_news_lg` (stopwords + tokens não-alfa + lemas ≤ 2 chars descartados); (ii) **Vocabulário** — `gensim.corpora.Dictionary` com `filter_extremes(no_below=5, no_above=0.5)` e conversão para *Bag-of-Words*; (iii) **Grid search de K** — para cada `K ∈ {3,5,7,8,10,12,15,20,25,30}`, treina `LdaMulticore` (passes=20) e calcula **C_v**; `K*` = pico (K=20 nos dois corpora); (iv) **Grid alpha × eta** — 15 combinações (passes=10) refinam os priors Dirichlet (Folha: `symmetric`/`0.01`; tweets: `0.1`/`None`); (v) **Treino final** (passes=20) + atribuição doc→tópico via `argmax(θ)` + nomeação LLM. Grids são **cacheados** (`lda_metrics.csv`, `lda_alpha_eta_grid.csv` no diretório-base) e reutilizados entre runs.

### 0.5 Nomeação de tópicos via LLM

Comum aos dois modelos: `gemma2:2b-instruct-q4_K_M` local (Ollama) recebe, por tópico, **50 keywords** + **3 documentos representativos** (centróide do cluster no BERTopic; maior probabilidade θ no LDA), com prompt PT-BR few-shot, regra "TEMA GERAL" (anti-over-specification), **anti-redundância acumulativa** (nomes já atribuídos entram no prompt seguinte) e deduplicação pós-geração.

---

## 1. Arquitetura geral

### DAG de execução

```mermaid
flowchart TD
    RAW["📁 data/raw/&lt;corpus&gt;/*.csv"]

    PRE["**01-preprocessing**\nclean · dedup · lang-filter · length-filter"]
    EMB["**02-embeddings**\nqwen3-embedding:8b · 4096d · L2-norm · cache .npy"]
    TM["**03-topic-modeling**"]

    BERT["**BERTopic**\nUMAP 5D → HDBSCAN\n→ c-TF-IDF + MMR\n→ pós-processamento 4 etapas"]
    LDA["**LDA**\nspaCy lemma → BoW\n→ grid search K (C_v)"]

    OUT["*_results.csv + métricas + visualizações"]

    RAW --> PRE
    PRE -->|"corpus_limpo.csv (latest-wins)"| EMB
    PRE -->|"corpus_limpo.csv (latest-wins)"| TM
    EMB -->|"embeddings_*.npy (latest-wins)"| TM
    TM --> BERT
    TM --> LDA
    BERT --> OUT
    LDA --> OUT
```

### Transferência de dados entre módulos (latest-wins)

Cada módulo grava num subdiretório **carimbado** `data/output/<corpus>/<corpus>_<AAAAMMDD_HHMMSS>/`, e o módulo seguinte lê a versão **mais recente direto de lá** via `resolve_latest_dir()` (em `_helpers.py`). Não se copia arquivos entre módulos — evita duplicação (~150MB) e dá versionamento + rastreabilidade.

| Artefato | Produzido em | Lido por (direto) |
|---|---|---|
| `corpus_limpo.csv` | `01-preprocessing/data/output/<corpus>/<stamp>/` | 02 e 03 (resolvem o mais recente) |
| `embeddings_*.npy` | `02-embeddings/data/output/<corpus>/<stamp>/` | 03-bertopic (resolve o mais recente) |

- **Resolução:** `resolve_latest_dir(base_output, contains=..., fallback_dir=...)` → subpasta carimbada mais nova que contém o arquivo; cai para layout plano legado e depois para `data/input/` (fallback).
- **Rastreabilidade:** cada run do 03 registra a versão do corpus (no `lda_metrics.csv`) e imprime `Versão do corpus` / `Versão dos embeddings`.
- A coluna `post_id` permanece como chave de cruzamento *end-to-end* entre quaisquer outputs.

---

## 2. Instalação

### Dependências

- **Python ≥ 3.10**
- **Ollama** rodando localmente em `http://localhost:11434` com os modelos:
  - `qwen3-embedding:8b` (embeddings de documentos, 4096d nativo)
  - `qwen3-embedding:0.6b` (métrica de coerência semântica — modelo leve dedicado)
  - `gemma2:2b-instruct-q4_K_M` (nomeação de tópicos via LLM)

### Setup do ambiente

```bash
python -m venv venv
source venv/bin/activate          # Linux/macOS
venv\Scripts\activate             # Windows PowerShell
pip install -r requirements.txt
python -m spacy download pt_core_news_lg
```

`requirements.txt` na raiz cobre todas as dependências Python do pipeline (com `scikit-learn` fixado em 1.5.2 — ver nota no Quick Start).

---

## 3. Estrutura do repositório

```
.
├── README.md                         # este arquivo
├── RESULTADOS_FINAIS.md              # relatório consolidado de resultados
├── requirements.txt
├── 01-preprocessing/
│   ├── configs/params.yaml
│   ├── notebooks/01_preprocessing.ipynb
│   └── data/{raw,input,output}/
├── 02-embeddings/
│   ├── configs/params.yaml
│   ├── notebooks/02_embeddings.ipynb
│   └── data/{input,output}/
└── 03-topic-modeling/
    ├── configs/params.yaml
    ├── notebooks/
    │   ├── _helpers.py                  # funções utilitárias consolidadas (2000+ linhas)
    │   ├── bertopic/
    │   │   ├── 00_template_bertopic.ipynb          # template para novo corpus
    │   │   ├── 01_bertopic_folha.ipynb             # Folha de S. Paulo (PT-BR) — padrão de visualização
    │   │   ├── 01_bertopic_tweets_bre2022.ipynb    # Tweets BR 2022 (PT-BR)
    │   │   ├── PIPELINE_BERTOPIC_FOLHA.md          # documentação do pipeline (folha)
    │   │   └── PIPELINE_TWEETS_BERTOPIC.md         # documentação do pipeline (tweets)
    │   └── lda/
    │       ├── 00_template_lda.ipynb               # template para novo corpus
    │       ├── 02_lda_folha.ipynb                  # Folha de S. Paulo (PT-BR)
    │       ├── 02_lda_tweets_bre2022.ipynb         # Tweets BR 2022 (PT-BR)
    │       ├── PIPELINE_LDA_FOLHA.md               # documentação do pipeline (folha)
    │       └── PIPELINE_TWEETS_LDA.md              # documentação do pipeline (tweets)
    └── data/{input,output}/
```

Cada módulo segue o padrão **notebooks-puros**: artefato primário é o `.ipynb`, sem `src/` Python e sem testes formais. Helpers reutilizáveis ficam em `notebooks/_helpers.py` (em `03-topic-modeling`, por complexidade).

---

## 4. Módulo `01-preprocessing` — Limpeza e padronização

### Propósito

Transformar arquivos heterogêneos em `data/raw/` em um `corpus_limpo.csv` padronizado, preservando sinal informativo (URLs, hashtags, menções, emojis semantizados) e descartando ruído (duplicatas, idioma errado, docs curtos demais).

### Algoritmo (7 passos)

| # | Etapa | Operação | Por que importa |
|---|---|---|---|
| 1 | **Carga** | `pd.read_csv` com `sep`/`encoding` do params.yaml; aplica `rename`, `drop`, `add_constants` | Normaliza schemas heterogêneos para um schema único |
| 2 | **Dedup** | Remove `NaN` e strings vazias; `drop_duplicates` exato | Elimina erros de coleta e reposts (principal fonte de atrito nos tweets: retweets) |
| 3 | **Limpeza** | Demojize Unicode → token semântico; `html.unescape`; regex `(.)\1{2,}` → `$1$1`; `\s+` → ` ` | Reduz vocabulário inflado sem perder ênfase. **Preserva URLs, @mentions, #hashtags** intactos |
| 4 | **Idioma** | `langdetect.detect()` (apenas docs ≥ 5 palavras); filtra docs ≠ `pt` | Remove spam multilíngue e bots |
| 5 | **Comprimento** | Descarta docs com `len(text) < min_chars` OU `n_palavras < min_words` | Evita fragmentos instáveis em LDA/BERTopic |
| 6 | **ID primária** | Preserva coluna `id_column` se existir; senão gera `post_0000`, `post_0001`, ... | Chave de cruzamento entre módulos |
| 7 | **Export** | Reordena colunas para `[post_id, text_column, message_raw, ...]`; salva UTF-8 em subdiretório carimbado | Schema previsível para downstream |

Para os tweets, há uma etapa adicional de **amostragem estratificada por mês** (`n_per_category=5000`, seed=42) — sobre-amostragem calibrada para compensar o atrito de 40–70% por mês (dedup de retweets + langdetect). Detalhes em `PIPELINE_TWEETS_BERTOPIC.md §4-5`.

### Métodos e bibliotecas

`pandas`, `langdetect`, `emoji` (demojize com locale PT), `html`, `re`, `pathlib`, `matplotlib`, `yaml`.

**Nenhuma lematização ou remoção de stopwords aqui** — essas operações são específicas de cada modelo downstream (LDA faz lematização própria via spaCy; BERTopic filtra stopwords no CountVectorizer).

### Parâmetros principais (`configs/params.yaml`)

| Chave | Função |
|---|---|
| `text_column` | Nome da coluna de texto após `rename` |
| `id_column` | Nome da coluna de ID (ou `null` para gerar `post_NNNN`) |
| `language` | ISO 639-1 (`pt`) — usado por `langdetect` |
| `csv.sep` / `csv.encoding` | Separador e encoding do CSV bruto |
| `rename` / `drop` / `add_constants` | Normalização de schema |
| `min_doc_length` / `min_words` | Filtros de comprimento |
| `emoji_handling` | `demojize_pt` |
| `sample.n_per_category` | Amostragem estratificada (tweets) |

Globais: `seed: 42`, `default_corpus`.

### Outputs

`data/output/<corpus>/<corpus>_<stamp>/corpus_limpo.csv` (UTF-8) + gráficos diagnósticos (distribuição de idiomas, caracteres e palavras).

---

## 5. Módulo `02-embeddings` — Vetorização densa

### Propósito

Produzir embeddings de documento (1 vetor por linha do `corpus_limpo.csv` mais recente) com um modelo multilíngue, cacheados em `.npy` para reutilização sem custo pelo `03-topic-modeling`.

### Algoritmo

1. **Resolução do corpus**: localiza o `corpus_limpo.csv` mais recente do módulo 01 (latest-wins).
2. **Verificação de cache**: procura `embeddings_<safe_model>_<suffix>.npy`. Se existe e o shape bate, carrega.
3. **Embedding em batch assíncrono**: `asyncio.Semaphore(5)`; POST a `http://localhost:11434/api/embeddings`.
4. **L2 normalize**: `emb / np.linalg.norm(emb)` — cosine vira dot product downstream.
5. **Stack + cast**: `np.stack(vecs).astype(np.float32)`.
6. **Persistência + sanity checks**: NaN/Inf, normas ≈ 1.0, variância por dimensão, UMAP 2D para inspeção visual.

### Parâmetros principais

```yaml
embeddings:
  models:
    - name: qwen3-embedding:8b
      backend: ollama
      dimension: null          # null = 4096d nativo (sem Matryoshka truncation)
      suffix: 4096d
      timeout: 120
```

### Inputs / Outputs

- **Input**: `corpus_limpo.csv` mais recente do módulo 01
- **Output**: `data/output/<corpus>/<corpus>_<stamp>/embeddings_qwen3-embedding_8b_4096d.npy` — shape `(n_docs, 4096)`, `float32`, L2-normalizado, ordem 1:1 com o CSV

### Performance

~50–200 docs/s dependendo do hardware do Ollama. O cache `.npy` torna re-execuções triviais (1–2s de I/O).

---

## 6. Módulo `03-topic-modeling` — Modelagem de tópicos

### Propósito

Descobrir tópicos latentes usando dois algoritmos complementares — **BERTopic** (denso, baseado em embeddings) e **LDA** (probabilístico clássico, BoW) — e avaliar/comparar os resultados via múltiplas métricas de coerência, diversidade e exclusividade.

### 6.1 BERTopic

#### Algoritmo

1. **Embeddings** pré-computados (módulo 02, resolvidos automaticamente).
2. **Redução dimensional**: UMAP 4096d → 5d (cosine, `min_dist=0.0`).
3. **Clustering**: HDBSCAN — outliers recebem rótulo `-1`.
4. **Representação**: c-TF-IDF por cluster + MMR (`diversity=0.2`).
5. **Pós-processamento em 4 etapas** (ordem obrigatória): `reduce_outliers → update_topics → reduce_topics → update_topics`.
6. **Macro-temas**: clustering hierárquico Ward sobre os embeddings dos tópicos (`macro_k=10`).
7. **Nomeação LLM** dos tópicos finais.

#### Hiperparâmetros (config compartilhada = Folha; tweets via `bertopic_overrides`)

```yaml
bertopic:
  embedding_model: qwen3-embedding:8b
  umap: {n_components: 5, n_neighbors: 10, min_dist: 0.0, metric: cosine}
  hdbscan: {min_cluster_size: 8, min_samples: null, cluster_selection_method: eom}
  min_topic_size: 8            # = mcs; não filtra clusters antes do reduce_topics
  mmr_diversity: 0.2
  reduce_topics_nr: 25         # K=24
  macro_k: 10
  vectorizer: {ngram_range: [1, 2]}
  reduce_outliers: {enabled: true, strategy: c-tf-idf, threshold: 0.15}

corpora:
  tweets_bre2022:
    bertopic_overrides:        # calibração própria (sweep de 108 combos)
      umap: {n_neighbors: 15}
      hdbscan: {min_cluster_size: 30, cluster_selection_method: leaf}
      reduce_outliers: {threshold: 0.05}   # recalibrado sob a estrutura leaf/mcs=30
```

> **Nota — `min_df` por corpus:** o `min_df` do vectorizer é definido **no notebook** (default `min_df=1` para folha/tweets), não no `params.yaml`.

#### Glossário dos hiperparâmetros estruturais

| Param | Componente | O que faz | Efeito de subir o valor |
|---|---|---|---|
| `n_neighbors` | UMAP | tamanho da vizinhança na projeção | mais **estrutura global** (clusters maiores); abaixar = mais estrutura local |
| `min_dist` | UMAP | distância mínima entre pontos no espaço reduzido | pontos mais espalhados; `0.0` = clusters compactos |
| `min_cluster_size` (mcs) | HDBSCAN | nº **mínimo de docs** para um grupo ser tópico | menos tópicos, maiores e mais robustos |
| `min_samples` | HDBSCAN | quão **conservador** é o clustering (densidade p/ ponto ser "núcleo") | **mais outliers (`-1`)**; abaixar = menos outliers, clusters mais ruidosos |
| `cluster_selection_method` | HDBSCAN | `eom` funde sub-clusters em grupos maiores; `leaf` seleciona as folhas mais finas | `eom` venceu p/ texto longo (Folha); `leaf` p/ texto curto (tweets) |
| `reduce_topics_nr` (nr) | pós-proc. | nº-alvo de tópicos após fundir os menores | força granularidade interpretável |

**`min_samples` em detalhe:** é o `k` usado no cálculo da *core distance* do HDBSCAN. **Quanto maior, mais documentos viram outlier (`-1`)**. É distinto do `min_cluster_size` (tamanho mínimo do cluster). Em texto curto e ruidoso (tweets) é o knob que mais afeta a taxa de outliers — por isso entra no grid search.

#### Grid search e sweeps (`_helpers.py`)

O BERTopic tem três varreduras sistemáticas (pontuam por C_v, Topic Diversity, Exclusividade c-TF-IDF, FREX e estabilidade Jaccard quando multi-seed). Ficam **desligadas por padrão** (custo de refit por combinação × seed) e são habilitadas em `configs/params.yaml > evaluation`:

| Função | Varre | Flag em `params.yaml` |
|---|---|---|
| `sweep_bertopic_grid` | `n_neighbors` × `min_cluster_size` × `min_samples` × `cluster_selection_method` × `reduce_topics_nr` | `run_param_sweep` |
| `sweep_outlier_strategies` | as 5 estratégias de `reduce_outliers` (`off`, `c-tf-idf`, `embeddings`, `probabilities`, `distributions`) | `run_outlier_sweep` |
| `sweep_outlier_threshold` | grade de `threshold` por estratégia | `run_threshold_sweep` |

Cada sweep grava `sweep_*_raw.csv` (linha por seed × combinação) e `sweep_*.csv` (agregado) no diretório do run. A seleção final usa um **composite score** (média normalizada de C_v + Exclusividade + cobertura + Diversity). Sweeps executados no projeto: 180 combinações estruturais (Folha), 108 (tweets), mais estratégias/threshold de outliers por corpus — protocolo completo em [`RESULTADOS_FINAIS.md`](RESULTADOS_FINAIS.md) §4.

> **Lição do projeto:** os sweeps de `reduce_outliers` são **dependentes da estrutura** UMAP/HDBSCAN — sempre que a estrutura mudar, re-rodar o sweep de outliers (nos tweets, o threshold ótimo mudou de 0.15 para 0.05 sob a estrutura nova, recuperando +21pp de cobertura).

### 6.2 LDA (Latent Dirichlet Allocation)

#### Algoritmo

1. **Lematização** via spaCy `pt_core_news_lg` (stopwords, tokens não-alfa e lemas ≤ 2 chars descartados).
2. **Dictionary + BoW**: `gensim.corpora.Dictionary`; `filter_extremes(no_below=5, no_above=0.5)`.
3. **Grid search K**: para `K ∈ {3,5,7,8,10,12,15,20,25,30}`, treina `LdaMulticore` (passes=20) e calcula **C_v**; escolhe `K*` (pico). Cache em `lda_metrics.csv`.
4. **Grid alpha × eta**: 15 combinações (passes=10), K* fixo. Cache em `lda_alpha_eta_grid.csv`.
5. **Modelo final** com `K*`, priors vencedores e passes=20; C_v **recomputada no modelo final** (valor reportado).
6. **Atribuição doc → tópico**: `argmax(θ)`; nomeação LLM.

#### Hiperparâmetros e resultados dos grids

```yaml
lda:
  k_range: [5, 30]
  no_below: 5
  no_above: 0.5
```

| | Folha | Tweets |
|---|---|---|
| K* (pico C_v) | 20 (plateau 20–30) | 20 (pico interior) |
| alpha / eta | symmetric / 0.01 | 0.1 / None |
| Vocabulário final | 17.303 palavras | 2.617 palavras |

### 6.3 Métricas de avaliação

Todas implementadas em `notebooks/_helpers.py`.

| Métrica | O que mede | Range | Aplicação |
|---|---|---|---|
| **C_v** (Röder et al. 2015) | Coerência via co-ocorrência das top keywords (gensim `CoherenceModel`) | [0, 1] | Seleção de K no LDA; avaliação de ambos os modelos (mesma amostra de 5k docs, seed=42 → comparável entre modelos) |
| **Topic Diversity** (Dieng et al. 2020) | Fração de keywords únicas no agregado dos tópicos | [0, 1] | Cross-model |
| **Exclusividade (c-TF-IDF)** | Concentração da massa de score de cada keyword num único tópico (matriz completa; no LDA, aplicada à matriz φ — mesma escala) | [0, 1] | Cross-model |
| **Coerência Semântica** | Similaridade cosseno média entre embeddings das top keywords (`qwen3-embedding:0.6b`, modelo leve dedicado) | [0, 1] | BERTopic |
| **FREX** (Airoldi & Bischof 2016) | Média harmônica frequência × exclusividade | [0, 1] | ⚠ **Não reportado** — saturado (~0.98 constante em todo top-N) nos dois corpora; bug em `compute_frex_score` pendente de auditoria |
| **Estabilidade (Jaccard)** | Jaccard médio entre tópicos do mesmo modelo em seeds distintos | [0, 1] | Desativada em produção (`stability_seeds=[42]`, single-seed) — validação multi-seed é trabalho futuro |
| **Perplexidade** | Fit probabilístico do LDA (in-sample — "perplexidade de treino") | menor = melhor | Diagnóstico secundário do LDA |

### 6.4 Protocolo de investigação — como a configuração final foi escolhida

Nenhum hiperparâmetro foi escolhido "no olho": cada valor da configuração é resultado de varredura sistemática, pontuada por um **composite score multi-objetivo** (média normalizada de C_v + Exclusividade + cobertura + Topic Diversity), com resultados persistidos em CSV. A investigação do BERTopic seguiu **5 camadas em ordem deliberada** — cada uma isola um fator e congela os anteriores:

| Camada | O que varre | Resultado |
|---|---|---|
| **1. Estrutura** (`sweep_bertopic_grid`, `reduce_outliers=off` para isolar o efeito) | `n_neighbors` × `mcs` × `min_samples` × `eom/leaf` × `reduce_nr` — 180 combos (Folha), 108 refits × 5 nr = 540 linhas (tweets) | Vencedores **opostos**: Folha `10/8/eom` (composite 0.843); tweets `15/30/leaf` (0.841) — config estrutural não transfere entre tipos de texto |
| **2. Granularidade** (`reduce_topics_nr` 10–30, pós-processamento barato) | K alvo após merge hierárquico | `nr=25` (K=24) nos dois corpora: nr=30 deixava tópicos duplicados; K=9 é grosseiro demais para análise qualitativa |
| **3. Outliers** (2 sweeps encadeados: estratégias com threshold=0 sobre deepcopy do modelo base, depois grade de threshold) | 5 estratégias; thresholds 0–0.30 | `c-tf-idf` vence nos dois corpora; threshold **0.15** (Folha) e **0.05** (tweets, recalibrado — sob `leaf/mcs=30` os outliers ficam vocabularmente mais próximos dos tópicos) |
| **4. Macro-temas** (`macro_k` 4–12, Ward sobre embeddings dos tópicos) | equilíbrio da distribuição de subtemas | `macro_k=10`; validação **externa** contra as editorias da Folha (9/10 macros coerentes; 1 catch-all documentado) |
| **5. Robustez top-N** (métricas por nº de keywords, 10–100) | qual top-N reportar | C_v @ top-10 (padrão Röder); foi esta camada que **expôs o bug do FREX** (constante quando deveria cair) |

**Lição central do protocolo:** os sweeps de outliers (camada 3) são **dependentes da estrutura** (camada 1) — nos tweets, herdar o threshold calibrado sob a estrutura antiga deixou 37.6% de outliers; o re-sweep sob a estrutura correta baixou para 16.5% (+21pp de cobertura, C_v inalterado). Sempre que a camada 1 mudar, re-rodar a camada 3.

A investigação do LDA usou **2 estágios de grid** com análise de alavancas: o grid de K move C_v em 0.182 (K=3→K=20) enquanto o grid α×η move só 0.013 — por isso o protocolo investe o custo computacional no K (passes=20) e economiza nos priors (passes=10). Vencedores por corpus na tabela da §6.2.

**Garantias de comparabilidade** que completam o protocolo: C_v dos dois modelos sobre **os mesmos 5k documentos** (seed=42, índices idênticos); exclusividade na mesma escala c-TF-IDF (LDA aplicada à matriz φ); mesmo pipeline de nomeação LLM; tabelas de sweep **recomputadas dos CSVs brutos** por revisão independente (o que inverteu a decisão leaf→eom na Folha); limitação single-seed declarada, não escondida.

#### Receita resultante por tipo de dataset

| Decisão | Texto longo formal (Folha) | Texto curto social (Tweets) |
|---|---|---|
| Lematização | **sim** (spaCy; docs = lemas + emojis) | **não** (distorce gírias/hashtags; usa texto limpo) |
| HDBSCAN | **eom + mcs pequeno (8)** — preserva ilhas finas | **leaf + mcs grande (30)** — ilhas densas e numerosas |
| UMAP `n_neighbors` | 10 | 15 |
| `reduce_topics_nr` | 25 (K=24) | 25 (mesmo critério, coincidiu) |
| `reduce_outliers` | c-tf-idf / 0.15 | c-tf-idf / 0.05 (recalibrado sob a estrutura própria) |
| LDA: K / α / η | 20 / symmetric / 0.01 | 20 / 0.1 / None |
| Stopwords | iterativas (descobertas nos rankings c-TF-IDF: `quot`, `seta`, `the`) | hashtags/handles **mantidos** (carregam a semântica do evento) |

Análise completa camada a camada (tabelas de composite, sweeps brutos, justificativas): [`RESULTADOS_FINAIS.md`](RESULTADOS_FINAIS.md) §4 e os `PIPELINE_*.md` de cada corpus.

### 6.5 Resultados dos runs de produção

| Métrica | Folha BERTopic | Folha LDA | Tweets BERTopic | Tweets LDA |
|---|---|---|---|---|
| K tópicos | 24 | 20 | 24 | 20 |
| C_v | 0.620 (top-10) | 0.657 | 0.679 (top-20) | 0.527 |
| Topic Diversity | 0.892 | 0.770 | 0.929 | 0.71 |
| Exclusividade | 0.542 | 0.457 | 0.778 | 0.817* |
| Outliers / Cobertura | 21.7% / 78.3% | 0% / 100% | 16.5% / 83.5% | 0% / 100% |

\* método de cálculo distinto do BERTopic — não comparar diretamente.

Análise completa (achados, análise qualitativa dos erros, desafios, limitações) em [`RESULTADOS_FINAIS.md`](RESULTADOS_FINAIS.md).

### 6.6 Inputs / Outputs

- **Inputs**: `corpus_limpo.csv` + `embeddings_*.npy` mais recentes (resolvidos automaticamente do output do 01/02)
- **Outputs** — subdiretório por execução: `data/output/<corpus>/<modelo>/<corpus>_<AAAAMMDD>_<HHMMSS>/` (onde `<modelo>` é `lda` ou `bertopic`). Rodar o mesmo notebook várias vezes **não sobrescreve** runs anteriores (`_helpers.make_run_output_dir`).
  - `bertopic_results.csv` / `lda_results.csv` — um documento por linha
  - `<model>_topics_for_eval.csv` — keywords por tópico; `<model>_topic_names.csv` — rótulos LLM
  - `bertopic_metrics.csv` / `lda_metrics.csv` — métricas agregadas do run
  - `bertopic_macro_temas.csv` / `bertopic_macro_k_sweep.csv` — macro-temas
  - `sweep_*.csv` — agregados/raw dos sweeps (quando habilitados)
  - PNGs diagnósticos (wordclouds, heatmaps, UMAP 2D, árvore macro) e HTMLs interativos (pyLDAvis, barchart Plotly, mapa de documentos, hierarquia, sankey)

> **Cache do LDA:** `lda_metrics.csv` (grid K) e `lda_alpha_eta_grid.csv` (grid de priors) vivem no **diretório-base** do modelo (ex.: `data/output/folha/lda/`), reutilizados entre execuções para não recomputar (~13 min + ~30 min).

Schema padrão dos `*_results.csv`:

| Coluna | Tipo | Conteúdo |
|---|---|---|
| `post_id` | str | Chave de cruzamento |
| `text` | str | Texto original |
| `topic_id` | int | ID do tópico (`-1` = outlier no BERTopic) |
| `topic_name` | str | Rótulo legível (nomeação LLM) |
| `topic_prob_distribution` | str (JSON) | Distribuição `θ` do doc sobre os tópicos |
| `topic_type` | str | `bertopic` \| `lda` |
| `granularity` | str | Sempre `unit` (1 linha por doc) |

---

## 7. Convenções globais

| Convenção | Valor / Regra |
|---|---|
| **Encoding** | UTF-8 em todos os CSVs (crítico para PT-BR: acentos, cedilha) |
| **Seed** | `42` em todos os RNGs (numpy, gensim, UMAP, langdetect) |
| **Chave de cruzamento** | `post_id` preservada *end-to-end* entre módulos |
| **Dimensão de embedding** | 4096d nativo do `qwen3-embedding:8b` (sem Matryoshka truncation) |
| **Ordem pós-processamento BERTopic** | `reduce_outliers → update_topics → reduce_topics → update_topics` (4 etapas — ordem obrigatória) |
| **Modelo de nomeação LLM** | lido de `params.yaml > llm.model` (sem hardcode nos notebooks) |
| **Saídas** | subdiretório carimbado `data/output/<corpus>/<modelo>/<corpus>_<data>_<hora>/` — não sobrescreve runs |
| **Dados brutos** | Nunca modifique arquivos em `data/raw/` — imutáveis por convenção |
| **Notebook por padrão** | Artefato primário é o `.ipynb`; sem `src/`, sem testes formais |

---

## 8. Estendendo o framework

> **Nota sobre os `params.yaml`:** os arquivos de configuração contêm as entradas dos corpora usados na dissertação (servem como exemplos vivos da estrutura esperada). Ao adicionar um corpus próprio, siga o padrão estrutural abaixo.

### Adicionar um novo corpus

1. **Coloque o CSV** em `01-preprocessing/data/raw/<novo_corpus>/`.
2. **Declare a entrada** em `01-preprocessing/configs/params.yaml` (text_column, id_column, language, csv, rename/drop/add_constants, filtros, emoji_handling).
3. **Replique a entrada** em `02-embeddings` e `03-topic-modeling/configs/params.yaml` (apenas os campos relevantes de cada módulo; no 03, inclua `token_pattern` com acentos PT-BR e, se necessário, `bertopic_overrides`).
4. **Rode os notebooks** em ordem (01 → 02 → 03), mudando apenas `CORPUS`/`CORPUS_ID` na primeira célula — a resolução latest-wins cuida da transferência.
5. **Calibre por sweep** se o corpus diferir em registro/tamanho de documento dos existentes: habilite `run_param_sweep` e depois `run_outlier_sweep`/`run_threshold_sweep` (nessa ordem — a calibração de outliers depende da estrutura escolhida).

### Adicionar um novo modelo de embedding

1. Em `02-embeddings/configs/params.yaml`, adicione um bloco em `embeddings.models` (name, backend, dimension, suffix, timeout).
2. Em `03-topic-modeling`, atualize `bertopic.embedding_model`.
3. Limpe o cache antigo (`embeddings_*.npy`) se quiser recomputar.

### Adicionar um novo modelo de tópico

Copie `00_template_bertopic.ipynb` ou `00_template_lda.ipynb`, implemente o pipeline e exporte no schema padrão (`post_id, topic_id, topic_name, topic_prob_distribution, topic_type, granularity`). Adicione métricas em `_helpers.py` se necessário. **Não quebre a assinatura de `export_results()`** — todos os notebooks dependem dela.

---

## 9. Princípios de design

| Princípio | Implementação |
|---|---|
| **Notebooks-puros** | Artefato primário é o `.ipynb`; sem código Python externo (exceto `_helpers.py` em `03-topic-modeling`) |
| **Corpus-agnostic** | Toda lógica de modelagem é genérica; configuração por corpus é I/O + overrides declarativos |
| **Reuso de cache** | Embeddings `.npy` e grids do LDA cacheados evitam recomputação cara |
| **Determinismo** | Seed global 42 fixa todos os RNGs |
| **Calibração por evidência** | Nenhum hiperparâmetro "no olho": sweeps sistemáticos com composite multi-objetivo, resultados persistidos em CSV |
| **Triangulação** | BERTopic + LDA no mesmo corpus, com C_v sobre a mesma amostra (seed=42) e exclusividade na mesma escala |
| **Versionamento de artefatos** | Saídas carimbadas + resolução latest-wins preservam todo o histórico de runs com rastreabilidade |

---

## 10. Licença e citação

Framework desenvolvido como artefato da dissertação de mestrado no **PPGEC/UPE** (Programa de Pós-Graduação em Engenharia da Computação, Universidade de Pernambuco).

Este software está disponível exclusivamente para consulta e revisão acadêmica. Qualquer uso, reprodução ou distribuição não autorizada é proibida — veja o arquivo [`LICENSE`](LICENSE) para os termos completos.

Para uso acadêmico, cite a dissertação correspondente quando disponível.
