from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import pingouin as pg


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def save_csv(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False)


def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = df.groupby(["chunking", "embedding"]).agg(
        recall_mean=("recall@k", "mean"),
        recall_std=("recall@k", "std"),
        recall_count=("recall@k", "count"),

        mrr_mean=("mrr", "mean"),
        mrr_std=("mrr", "std"),
        mrr_count=("mrr", "count"),

        ndcg_mean=("ndcg@k", "mean"),
        ndcg_std=("ndcg@k", "std"),
        ndcg_count=("ndcg@k", "count"),
    ).reset_index()

    # 95% CI
    summary["recall_ci95"] = 1.96 * summary["recall_std"] / (summary["recall_count"] ** 0.5)
    summary["mrr_ci95"] = 1.96 * summary["mrr_std"] / (summary["mrr_count"] ** 0.5)
    summary["ndcg_ci95"] = 1.96 * summary["ndcg_std"] / (summary["ndcg_count"] ** 0.5)

    # DROPS std + count (keeps only mean + CI for reporting)
    summary = summary[[
        "chunking",
        "embedding",
        "recall_mean", "recall_ci95",
        "mrr_mean", "mrr_ci95",
        "ndcg_mean", "ndcg_ci95"
    ]]

    embedding_order = ["openai-small", "openai-large"]
    chunking_order = ["sentence", "recursive", "token"]


    summary["chunking"] = pd.Categorical(
        summary["chunking"],
        categories=chunking_order,
        ordered=True
    )


    summary["embedding"] = pd.Categorical(
        summary["embedding"],
        categories=embedding_order,
        ordered=True
    )

    summary = summary.sort_values(["chunking", "embedding"])
    return summary


def create_barplots(summary: pd.DataFrame, output_dir: Path):
    metrics = [
        ("recall_mean", "recall_ci95", "Recall@k", "barplot_recall_ci95.png"),
        ("mrr_mean", "mrr_ci95", "MRR", "barplot_mrr_ci95.png"),
        ("ndcg_mean", "ndcg_ci95", "nDCG@k", "barplot_ndcg_ci95.png"),
    ]

    for mean_col, ci_col, title, filename in metrics:
        plt.figure(figsize=(8, 4))

        x = range(len(summary))

        plt.bar(
            x,
            summary[mean_col],
            yerr=summary[ci_col],
            capsize=5,
            width=0.4
        )
        labels = [
             f"{chunking}\n{embedding}"
             for chunking, embedding in zip(summary["chunking"], summary["embedding"])
        ]

        plt.xticks(x, labels, fontsize=6)

        plt.ylim(0, 1.05)

        plt.ylabel(f"Mean {title} with 95% CI")
        plt.xlabel("Chunking Strategy and Embedding Model")

        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=300)
        plt.close()


def format_anova_result(anova: pd.DataFrame, df: pd.DataFrame) -> str:
    row = anova.iloc[0]
    ## Extract degrees of freedom to show: F(1, 158)
    if "ddof1" in anova.columns and "ddof2" in anova.columns:
        df1 = int(row["ddof1"])
        df2 = int(row["ddof2"])
    else:
        df1 = int(row["DF"])
        df2 = df["query_id"].nunique() - 1
   
    f_value = row["F"]
    p_value = row["p_unc"]
    eta = row["ng2"]
  
    significance = "statistically significant" if p_value < 0.05 else "not statistically significant"
    
    return (
        f"A one-way repeated-measures ANOVA showed a {significance} "
        f"effect of embedding model on nDCG@k, "
        f"F({df1}, {df2}) = {f_value:.2f}, "
        f"p = {p_value:.4f}, η²g = {eta:.4f}."
    )


def run_two_way_anova_ndcg_repeated_measures(df: pd.DataFrame, output_dir: Path):
    anova = pg.rm_anova(
        dv="ndcg@k",
        within=["embedding", "chunking"],
        subject="query_id",
        data=df,
        detailed=True
    )
    anova.to_csv(
        output_dir / "anova_ndcg_results.csv",
        index=False)

    print(anova)

    return anova


def run_pipeline(input_file: Path, output_dir: Path):
    df = load_csv(input_file)

    summary = compute_summary(df)
    save_csv(summary, output_dir / "summary.csv")

    create_barplots(summary, output_dir)

    run_two_way_anova_ndcg_repeated_measures(df, output_dir)


if __name__ == "__main__":
    BASE = Path(__file__).resolve().parent.parent

    input_file = BASE / "data" / "results" / "analysis" / "final_results.csv"
    output_dir = BASE / "data" / "results" / "analysis" / "plots"

    output_dir.mkdir(parents=True, exist_ok=True)

    run_pipeline(input_file, output_dir)