# NaiveRAG_embedding_evaluation

An experimental pipeline that measures how the **embedding model** and the **chunking strategy** affect retrieval in a naive Retrieval-Augmented Generation (RAG) system. It splits the EU General Data Protection Regulation (GDPR) into chunks with three strategies and embeds them with two OpenAI models. It then retrieves the top 5 chunks for 159 queries and scores each configuration with Recall@5, MRR and nDCG@5.

<img width="1200" alt="Mean nDCG@5 with 95% confidence intervals for each configuration" src="data/results/analysis/plots/barplot_ndcg_ci95.png" />

## Why this study?

Chunking determines the boundaries and amount of context in each retrieval unit, which in turn shapes the information the embedding model receives. The retriever relies on vector representations that capture semantic relationships between texts, so embedding models form the foundation of similarity-based retrieval and directly influence retrieval performance in RAG systems. This study tests both choices under controlled conditions:

- **Controlled comparison.** All six configurations (2 embedding models × 3 chunking strategies) use the same corpus, the same queries, the same chunk size (256 tokens) and the same k = 5.
- **Repeated runs.** The full experiment was run five times, and the results were averaged per query.
- **Statistical testing.** Differences in nDCG@5 were tested with a two-way repeated-measures ANOVA, with effect sizes reported. Mean scores alone are not used as proof.


**Main finding:** chunking strategy had a larger effect on retrieval than the choice of embedding model. Sentence-based chunking performed best with both models. All effect sizes are small.

## How it works

1. **PDF extraction.** Extracts all 99 GDPR articles from the PDF into JSON format.
2. **Structuring.** Selects 55 of the 99 articles and converts them into a hierarchical JSON format (article → paragraph → subpoint).
3. **Query dataset.** Generates one question per paragraph, each linked to its source article and paragraph. `gpt-4o-mini` then rewrites the questions into natural, self-contained queries, giving 159 queries in total.
4. **Chunking.** Turns each paragraph and subpoint into a document with metadata, then splits it with three [Chonkie](https://docs.chonkie.ai) chunkers.
5. **Indexing and retrieval.** Embeds the chunks into LlamaIndex's `VectorStoreIndex` and retrieves the top 5 chunks per query.
6. **Evaluation.** A retrieved chunk counts as relevant if its `article_number` and `paragraph_id` match the query's source paragraph (binary relevance). Recall@5, MRR and nDCG@5 are computed with `rank_eval`.
7. **Analysis.** Averages the five runs per query, then produces summary statistics, bar plots with 95% confidence intervals and the ANOVA (`pandas`, `matplotlib`, `pingouin`).


## Installation

You need Python 3.11 or newer.

```bash
git clone https://github.com/d22abdha/NaiveRAG_embedding_evaluation.git
cd NaiveRAG_embedding_evaluation

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Configuration

Embedding and query rewriting use the OpenAI API. Set your key as an environment variable before you run anything.

You can get a key at [platform.openai.com](https://platform.openai.com). 
```bash
export OPENAI_API_KEY="sk-your-key-here"     # Windows (cmd): set OPENAI_API_KEY=sk-your-key-here
```

## Running the experiments

The processed corpus, queries and chunks are already included. Run the pipeline from inside `naive_rag_pipeline/`:

```bash
cd naive_rag_pipeline
python run_experiments.py --all --runs 5      # all six configurations, five runs
cd ..
python analysis/aggregate_runs.py
python analysis/evaluation_analysis.py
pip install -r requirements.txt
```



## Project structure

```
NaiveRAG_embedding_evaluation/
├── preprocessing/
│   ├── extract_raw_gdpr_pdf.py                 # PDF → gdpr_articles.json
│   ├── extract_specific_articles.py            # 55 selected articles → hierarchical JSON
│   ├── generate_dataset.py                     # one question per paragraph
│   └── convert_queries_to_natural_language.py  # rewrites queries with gpt-4o-mini
├── naive_rag_pipeline/
│   ├── chunking.py            # builds the three chunk files
│   ├── chunking_config.py     # loads chunk files as LlamaIndex documents
│   ├── embedding_config.py    # selects the embedding model
│   ├── index.py               # builds the vector index
│   ├── retrieval.py           # top-k retrieval
│   ├── ground_truth.py        # relevant chunks per query
│   ├── evaluation.py          # Recall@k, MRR, nDCG@k
│   └── run_experiments.py     # runs one or all configurations
├── analysis/
│   ├── aggregate_runs.py      # averages the runs per query
│   └── evaluation_analysis.py # summary, plots and ANOVA
├── data/
│   ├── pdf/                   # GDPR source PDF
│   ├── corpus/                # extracted and structured articles
│   ├── queries/               # query datasets (final: final_rewritten_queries.json)
│   ├── chunks/                # recursive.json, sentence.json, token.json
│   └── results/               # metrics, retrieval logs and analysis
├── requirements.txt
└── README.md
```

## Limitations

- Only one corpus (the GDPR) and two embedding models from the same provider were tested.
- Only the retrieval step is evaluated. Answer generation is outside the scope of the study.


## Built with

- **[LlamaIndex](https://www.llamaindex.ai/)**: indexing and vector retrieval.
- **[Chonkie](https://docs.chonkie.ai)**: recursive, sentence and token chunkers.
- **[OpenAI](https://platform.openai.com)**: embedding models and query rewriting.
- **[rank_eval](https://github.com/AmenRa/rank_eval)**: retrieval metrics.
- **[pingouin](https://pingouin-stats.org/)**: repeated-measures ANOVA.
- **[EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj)**: the GDPR source text.

## Citation

If you use this code or data in your research, please cite the thesis:

> Hassan, A. (2026). *Evaluating the Impact of Embedding Models and Chunking Strategies on Retrieval Performance in Naive RAG* [Bachelor's thesis, University of Skövde].

**BibTeX:**


```bibtex
@thesis{hassan2026naiverag,
  author = {Hassan, Abdishakur},
  title  = {Evaluating the Impact of Embedding Models and Chunking Strategies on Retrieval Performance in Naive RAG},
  type   = {Bachelor's thesis},
  school = {University of Skövde},
  year   = {2026}
}
```
