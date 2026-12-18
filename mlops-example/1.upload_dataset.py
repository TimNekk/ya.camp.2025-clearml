from pathlib import Path

import polars as pl
from clearml import Dataset

Path("data/raw").mkdir(parents=True, exist_ok=True)

df = pl.read_csv(
    "data/train.csv",
    has_header=False,
    new_columns=["Polarity", "Title", "Review"],
    n_rows=75000,
)

parent = None

for index in range(3):
    batch = df.slice(index * 25000, 25000)

    path = f"data/raw/batch_{index}.csv"
    batch.write_csv(path)

    dataset = Dataset.create(
        dataset_name="Amazon reviews demo dataset",
        dataset_project="Amazon reviews demo",
        dataset_version=f"1.{index}",
        parent_datasets=[parent] if parent else [],
    )

    dataset.add_files(path=path)
    dataset.upload()
    dataset.finalize()

    print(f"Version 1.{index} uploaded: {dataset.id}")

    parent = dataset