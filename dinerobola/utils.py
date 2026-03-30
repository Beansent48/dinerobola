from textwrap import shorten


def format_result_row(row):
    return {
        "player_name": row.get("player_name", ""),
        "main_position": row.get("main_position", ""),
        "secondary_position": row.get("secondary_position", ""),
        "dominant_foot": row.get("dominant_foot", ""),
        "age": row.get("age", ""),
        "height_cm": row.get("height_cm", ""),
        "goals_per90": row.get("goals_per90", ""),
        "assists_per90": row.get("assists_per90", ""),
        "similarity_score": row.get("similarity_score", row.get("weighted_structured_score", "")),
    }


def print_results_table(df, max_rows=10):
    if df.empty:
        print("No results.")
        return

    cols = [c for c in [
        "player_name",
        "main_position",
        "secondary_position",
        "dominant_foot",
        "age",
        "height_cm",
        "goals_per90",
        "assists_per90",
        "similarity_score",
        "weighted_structured_score",
    ] if c in df.columns]

    print(df[cols].head(max_rows).to_string(index=False))


def print_profile(row):
    print(f"Name: {row['player_name']}")
    print(f"Nationality: {row['nationality']}")
    print(f"Age: {row['age']}")
    print(f"Dominant foot: {row['dominant_foot']}")
    print(f"Main position: {row['main_position']}")
    print(f"Secondary position: {row['secondary_position']}")
    print(f"Height: {row['height_cm']} cm")
    print(f"Weight: {row['weight_kg']} kg")
    print("\nScout report:")
    print(shorten(str(row["scout_report"]), width=500, placeholder="..."))