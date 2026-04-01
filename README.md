# ticket_classification_pipeline

## Português

`ticket_classification_pipeline` é um projeto de Machine Learning clássico que mostra, do zero, a estruturação de um pipeline de classificação de tickets. A proposta é simular um fluxo real de NLP operacional: geração da base, versionamento do dado bruto, split estratificado, vetorização textual, comparação entre modelos, seleção do melhor candidato e persistência de artefatos.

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

### Topologia do projeto

- [src/data_factory.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/ticket_classification_pipeline/src/data_factory.py)
  gera o dataset de tickets e o persiste em `data/raw/tickets.csv`;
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

### Execução

```bash
python3 main.py
python3 -m unittest discover -s tests -v
python3 -m py_compile main.py src/data_factory.py src/pipeline.py
```

## English

`ticket_classification_pipeline` is a classic Machine Learning project that builds a ticket classification pipeline from scratch, covering data generation, split strategy, TF-IDF vectorization, model benchmarking, selection, and artifact persistence.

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
