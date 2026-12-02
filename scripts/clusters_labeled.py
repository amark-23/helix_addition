"""Label-free clustering of the labeled features, every setting.

Output: results/clusters_labeled/ (data.csv, params.json) and a printed table.
"""
import pandas as pd

from helixadd import clusters

pd.set_option("display.width", 200)
df = clusters.run_settings()
print(df.round(2).to_string(index=False))
