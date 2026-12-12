import pandas as pd

def format_main_results_table(df: pd.DataFrame):
    """
    Formats the main results for the manuscript.
    """
    return df.to_markdown(index=False)
