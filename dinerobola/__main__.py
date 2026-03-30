import argparse
from pathlib import Path

from .data_loader import load_dataset
from .preprocessing import preprocess_dataset
from .baselines import build_tfidf, tfidf_recommend_similar, weighted_structured_retrieval
from .embeddings import load_embedding_model, prepare_texts_for_model, encode_texts
from .recommenders import recommend_by_player, retrieve_by_query, build_structured_matrix, structured_recommend_similar
from .utils import print_results_table, print_profile


def build_parser():
    parser = argparse.ArgumentParser(
        prog="dinerobola",
        description="Football scouting recommendation package."
    )

    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Optional path to dataset CSV. Defaults to data/dataset.csv"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # replace
    replace_parser = subparsers.add_parser("replace", help="Find replacement players for a target player")
    replace_parser.add_argument("player_name", type=str)
    replace_parser.add_argument("--method", choices=["hf", "bge", "minilm", "e5", "tfidf", "structured"], default="hf")
    replace_parser.add_argument("--top-k", type=int, default=5)

    # search
    search_parser = subparsers.add_parser("search", help="Search players from a free-text scouting query")
    search_parser.add_argument("--query", required=True, type=str)
    search_parser.add_argument("--method", choices=["hf", "bge", "minilm", "e5", "tfidf", "weighted"], default="hf")
    search_parser.add_argument("--top-k", type=int, default=5)

    # profile
    profile_parser = subparsers.add_parser("profile", help="Show a player profile")
    profile_parser.add_argument("player_name", type=str)

    # compare
    compare_parser = subparsers.add_parser("compare", help="Compare two player profiles")
    compare_parser.add_argument("player_a", type=str)
    compare_parser.add_argument("player_b", type=str)

    return parser


def get_player_row(data, player_name: str):
    matches = data[data["player_name"].str.lower() == player_name.lower()]
    if matches.empty:
        raise ValueError(f"Player '{player_name}' not found.")
    return matches.iloc[0]


def main():
    parser = build_parser()
    args = parser.parse_args()

    raw_df = load_dataset(args.data)
    df = preprocess_dataset(raw_df)

    if args.command == "replace":
        print(f"[COMMAND] replace")
        print(f"[PLAYER] {args.player_name}")
        print(f"[METHOD] {args.method}")
        print(f"[TOP_K] {args.top_k}")
        print("-" * 60)
        if args.method in {"hf", "bge", "minilm", "e5"}:
            model = load_embedding_model(args.method)
            texts = prepare_texts_for_model(args.method, df["text_variant_b"].tolist(), mode="passage")
            embeddings = encode_texts(model, texts, normalize=True)
            results = recommend_by_player(args.player_name, df, embeddings, top_k=args.top_k)
            print_results_table(results)

        elif args.method == "tfidf":
            _, tfidf_matrix = build_tfidf(df, text_col="scout_report")
            results = tfidf_recommend_similar(args.player_name, df, tfidf_matrix, top_k=args.top_k)
            print_results_table(results)

        elif args.method == "structured":
            X, _ = build_structured_matrix(df)
            results = structured_recommend_similar(args.player_name, df, X, top_k=args.top_k)
            print_results_table(results)

    elif args.command == "search":
        print(f"[COMMAND] search")
        print(f"[QUERY] {args.query}")
        print(f"[METHOD] {args.method}")
        print(f"[TOP_K] {args.top_k}")
        print("-" * 60)
        if args.method in {"hf", "bge", "minilm", "e5"}:
            model = load_embedding_model(args.method)
            texts = prepare_texts_for_model(args.method, df["text_variant_b"].tolist(), mode="passage")
            embeddings = encode_texts(model, texts, normalize=True)
            results = retrieve_by_query(args.query, df, embeddings, model, args.method, top_k=args.top_k)
            print_results_table(results)

        elif args.method == "tfidf":
            vectorizer, tfidf_matrix = build_tfidf(df, text_col="scout_report")
            query_vec = vectorizer.transform([args.query])
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np

            scores = cosine_similarity(query_vec, tfidf_matrix)[0]
            top_idx = np.argsort(scores)[::-1][:args.top_k]
            results = df.iloc[top_idx].copy()
            results["similarity_score"] = scores[top_idx]
            print_results_table(results)

        elif args.method == "weighted":
            results = weighted_structured_retrieval(args.query, df, top_k=args.top_k)
            print_results_table(results)

    elif args.command == "profile":
        print(f"[COMMAND] profile")
        print(f"[PLAYER] {args.player_name}")
        print("-" * 60)
        row = get_player_row(df, args.player_name)
        print_profile(row)

    elif args.command == "compare":
        print(f"[COMMAND] compare")
        print(f"[PLAYER_A] {args.player_a}")
        print(f"[PLAYER_B] {args.player_b}")
        print("-" * 60)
        row_a = get_player_row(df, args.player_a)
        row_b = get_player_row(df, args.player_b)

        print("PLAYER A")
        print_profile(row_a)
        print("\n" + "=" * 60 + "\n")
        print("PLAYER B")
        print_profile(row_b)


if __name__ == "__main__":
    main()