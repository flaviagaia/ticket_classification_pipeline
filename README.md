# ticket_classification_pipeline

## Português

`ticket_classification_pipeline` é um projeto de Machine Learning clássico que mostra, do zero, a estruturação de um pipeline de classificação de tickets. A proposta é simular um fluxo real de NLP operacional: geração da base, versionamento do dado bruto, split estratificado, vetorização textual, comparação entre modelos, seleção do melhor candidato e persistência de artefatos.

### Storytelling técnico: o que significa construir pipelines de Machine Learning do zero

Construir um pipeline de Machine Learning do zero não é apenas treinar um modelo. Na prática, significa organizar uma cadeia reproduzível de decisões técnicas que começa no dado bruto e termina em um artefato utilizável por outro sistema. Um pipeline bem estruturado precisa responder, de forma explícita, a perguntas como:

- de onde os dados vêm;
- como eles são materializados e versionados;
- como o split entre treino e teste é definido;
- quais transformações são aplicadas antes do modelo;
- como diferentes candidatos são comparados;
- qual métrica governa a seleção final;
- quais artefatos precisam ser persistidos para reuso e auditoria.

Em outras palavras, um pipeline de ML é a camada que transforma experimentação em processo. Ele reduz ambiguidade, permite repetibilidade, facilita troubleshooting e cria uma base clara para evolução futura, seja para batch scoring, serving online, monitoramento ou reentreinamento.

### Storytelling técnico: o que é um pipeline de classificação de tickets

Em operações de suporte, service desk e atendimento, um dos primeiros problemas de ML costuma ser o roteamento automático de chamados. Antes de pensar em agentes ou LLMs, existe um ganho enorme em resolver bem a etapa clássica: transformar texto curto em categorias operacionais confiáveis.

Este projeto foi desenhado para mostrar exatamente isso. Em vez de pular direto para uma interface ou um chatbot, ele explicita o pipeline base de ML supervisionado:

- ingestão do dado bruto;
- estruturação e validação do dataset;
- split reprodutível;
- vetorização com `TF-IDF`;
- benchmark entre modelos lineares e probabilísticos;
- persistência do melhor modelo e do relatório final.

### Objetivo técnico

- construir um dataset sintético reproduzível de tickets;
- classificar tickets em categorias operacionais;
- comparar `Logistic Regression`, `LinearSVC` e `MultinomialNB`;
- selecionar o melhor modelo por `macro_f1`;
- persistir artefatos de modelo e métricas.

### Como estruturar um pipeline de ML do zero

Este repositório foi organizado para espelhar a estrutura mínima recomendada de um pipeline supervisionado:

1. `raw data layer`
   materializa a base original em um formato simples e reexecutável;
2. `feature preparation layer`
   define como o texto bruto será convertido em representação vetorial;
3. `training layer`
   treina múltiplos candidatos sob a mesma estratégia de split;
4. `evaluation layer`
   compara modelos sob uma métrica principal consistente;
5. `artifact layer`
   persiste modelo, métricas e relatório final para consumo posterior.

Nesse projeto, a transformação é feita dentro do próprio `Pipeline` do `scikit-learn`, o que ajuda a manter preprocessing e modelo acoplados de forma segura no artefato salvo em `joblib`.

### Topologia do projeto

- [src/data_factory.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/ticket_classification_pipeline/src/data_factory.py)
  gera o dataset de tickets e o persiste em `data/raw/tickets.csv`; a escrita do CSV é atômica para evitar leituras parciais;
- [src/pipeline.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/ticket_classification_pipeline/src/pipeline.py)
  executa split, treino, benchmark, seleção do melhor modelo e materialização dos artefatos;
- [main.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/ticket_classification_pipeline/main.py)
  runner consolidado;
- [tests/test_pipeline.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/ticket_classification_pipeline/tests/test_pipeline.py)
  valida o contrato e a qualidade mínima do pipeline.

### Pipeline

```mermaid
flowchart LR
    A["Generate raw tickets"] --> B["Train/test split"]
    B --> C["TF-IDF vectorization"]
    C --> D["Train candidate models"]
    D --> E["Select best by macro F1"]
    E --> F["Persist model and metrics"]
```

### Estratégia de modelagem

O pipeline usa três candidatos clássicos para NLP supervisionado com texto curto:

- `Logistic Regression`
  baseline linear forte e interpretável para classificação multilabel/multiclasse;
- `LinearSVC`
  alternativa linear robusta para espaços esparsos de alta dimensionalidade;
- `MultinomialNB`
  baseline probabilístico barato e frequentemente competitivo em problemas com `TF-IDF`.

Todos os candidatos compartilham o mesmo bloco de representação textual:

- `TfidfVectorizer(ngram_range=(1, 2), min_df=2)`

Essa escolha cria um espaço vetorial esparso com unigramas e bigramas, capturando tanto termos isolados quanto padrões locais de linguagem, sem exigir embeddings ou dependências mais pesadas.

### Estratégia de avaliação

- `train_test_split`
  com `stratify=dataframe["category"]` para manter equilíbrio entre classes;
- `macro_f1`
  usado como métrica principal de seleção, porque distribui o peso igualmente entre categorias;
- `accuracy`
  mantida como métrica complementar;
- `classification_report`
  persistido para análise posterior por classe.

### Contrato de saída

O runner retorna um `JSON` com:

- `dataset_rows`
- `train_rows`
- `test_rows`
- `class_count`
- `selected_model`
- `candidate_results`
- `selected_model_accuracy`
- `selected_model_macro_f1`
- `class_distribution`
- `classification_report`
- caminhos dos artefatos persistidos

### Artefatos gerados

- `data/raw/tickets.csv`
- `artifacts/best_model.joblib`
- `artifacts/metrics.json`
- `data/processed/ticket_classification_report.json`

### Resultados atuais

- `dataset_rows = 480`
- `train_rows = 360`
- `test_rows = 120`
- `class_count = 4`
- `selected_model = logistic_regression`
- `selected_model_accuracy = 1.0`
- `selected_model_macro_f1 = 1.0`

### Observações de benchmark

- O dataset deste MVP é sintético e controlado, com categorias semanticamente bem separadas, então o resultado atual deve ser lido como validação estrutural do pipeline e não como evidência de performance em ambiente produtivo.
- O objetivo central aqui é mostrar a organização correta de um pipeline supervisionado de NLP, incluindo ingestão, split, benchmark entre modelos, persistência de artefatos e teste automatizado.
- Em uma evolução real, o próximo passo seria substituir a base sintética por tickets históricos anotados e avaliar robustez fora de distribuição.
- A coluna `scenario_family` foi mantida no dataset para permitir evoluções futuras de avaliação por grupos ou famílias de tickets, caso se queira endurecer o protocolo de generalização.

### Execução

```bash
python3 main.py
python3 -m unittest discover -s tests -v
python3 -m py_compile main.py src/data_factory.py src/pipeline.py
```

## English

`ticket_classification_pipeline` is a classic Machine Learning project that builds a ticket classification pipeline from scratch, covering data generation, split strategy, TF-IDF vectorization, model benchmarking, selection, and artifact persistence.

### Technical framing: what it means to build ML pipelines from scratch

Building a Machine Learning pipeline from scratch is not just about training a model. In practice, it means organizing a reproducible chain of technical decisions that starts with raw data and ends with an artifact that another system can actually consume. A well-structured pipeline makes explicit:

- where the data comes from;
- how it is materialized and versioned;
- how train/test separation is defined;
- which transformations happen before the model;
- how candidate models are benchmarked;
- which metric governs the final selection;
- which artifacts must be persisted for reuse and auditability.

This is what turns experimentation into process. A pipeline reduces ambiguity, improves repeatability, and creates the foundation for later serving, monitoring, or retraining stages.

### How to structure an ML pipeline from scratch

This repository mirrors a minimal supervised pipeline architecture:

1. `raw data layer`
2. `feature preparation layer`
3. `training layer`
4. `evaluation layer`
5. `artifact layer`

The text transformation is embedded inside the `scikit-learn` `Pipeline`, so preprocessing and model logic are serialized together in the persisted artifact.

### Modeling strategy

The project benchmarks three classic candidates for short-text NLP:

- `Logistic Regression`
- `LinearSVC`
- `MultinomialNB`

All candidates share:

- `TfidfVectorizer(ngram_range=(1, 2), min_df=2)`

### Evaluation strategy

- stratified `train_test_split`
- `macro_f1` as the primary selection metric
- `accuracy` as a complementary metric
- full `classification_report` persisted as part of the output contract

### Current results

- `dataset_rows = 480`
- `train_rows = 360`
- `test_rows = 120`
- `class_count = 4`
- `selected_model = logistic_regression`
- `selected_model_accuracy = 1.0`
- `selected_model_macro_f1 = 1.0`

### Benchmark note

- The dataset in this MVP is synthetic and intentionally controlled, so the current score should be interpreted as a structural validation of the pipeline rather than a production-grade estimate.
- The main value of the repository is the end-to-end ML pipeline design: raw data generation, split strategy, TF-IDF vectorization, model comparison, artifact persistence, and automated validation.
