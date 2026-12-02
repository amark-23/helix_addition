"""Spectrum clustering of all scored features: where do the unclear features land?

Output: results/clusters_all/ (data.csv, params.json) and one table per setting.
"""
import pandas as pd

from helixadd import clusters

pd.set_option("display.width", 200)
df = clusters.run_all()
for method, k in clusters.ALL_SETTINGS:
    setting = f"{method} {k or ''}".strip()
    print(f"\n{setting}")
    print(clusters.unclear_share(df, setting).round(2).to_string())
