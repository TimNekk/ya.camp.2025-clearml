from clearml import PipelineController


def split_dataset(version, test_size, random_state):
    from pathlib import Path

    import polars as pl
    from clearml import Dataset
    from sklearn.model_selection import train_test_split

    dataset = Dataset.get(
        dataset_project="Amazon reviews demo",
        dataset_name="Amazon reviews demo dataset",
        dataset_version=str(version),
    )

    path = Path(dataset.get_local_copy())

    df = pl.concat([
        pl.read_csv(file)
        for file in sorted(path.glob("batch_*.csv"))
    ]).with_row_index()

    train, test = train_test_split(
        df.to_pandas(),
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=df["Polarity"].to_list(),
    )

    print(f"Train: {len(train)}, Test: {len(test)}")

    train.to_csv("raw_train.csv", index=False)
    test.to_csv("raw_test.csv", index=False)

    result = Dataset.create(
        dataset_project="Amazon reviews demo",
        dataset_name="Amazon reviews demo dataset",
        dataset_version=f"{version}.1",
        parent_datasets=[dataset],
    )

    result.add_files("raw_train.csv")
    result.add_files("raw_test.csv")
    result.upload()
    result.finalize()

    return result.id


def process_dataset(dataset_id, frame_name, version, postfix):
    from pathlib import Path

    import polars as pl
    from clearml import Dataset

    dataset = Dataset.get(dataset_id=dataset_id)
    path = Path(dataset.get_local_copy())

    df = pl.read_csv(path / f"raw_{frame_name}.csv")

    df = df.with_columns(
        pl.col("Review")
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all(r"[^a-z ]", " ")
        .str.extract_all(r"[a-z]+")
        .alias("corpus")
    )

    print(f"Processed {len(df)} reviews")

    filename = f"processed_{frame_name}.parquet"
    df.write_parquet(filename)

    result = Dataset.create(
        dataset_project="Amazon reviews demo",
        dataset_name="Amazon reviews demo dataset",
        dataset_version=f"{version}.{postfix}",
        parent_datasets=[dataset],
    )

    result.add_files(filename)
    result.upload()
    result.finalize()

    return result.id


pipe = PipelineController(
    name="Amazon Reviews Data Preparation",
    project="Amazon reviews demo",
    version="1.0.0",
)

pipe.add_parameter(name="dataset_version", default="1.1")
pipe.add_parameter(name="test_size", default=0.2)
pipe.add_parameter(name="random_state", default=42)

packages = [
    "clearml==2.4.1",
    "polars>=1.31,<2",
    "pandas>=2.3,<3",
    "pyarrow>=20,<21",
    "numpy==1.26.4",
    "scikit-learn==1.2.2",
]

pipe.add_function_step(
    name="train_test_split",
    function=split_dataset,
    function_kwargs={
        "version": "${pipeline.dataset_version}",
        "test_size": "${pipeline.test_size}",
        "random_state": "${pipeline.random_state}",
    },
    function_return=["dataset_id"],
    execution_queue="services",
    packages=packages,
    cache_executed_step=True,
)

for frame_name, postfix in [("train", "2"), ("test", "3")]:
    pipe.add_function_step(
        name=f"{frame_name}_processing",
        function=process_dataset,
        function_kwargs={
            "dataset_id": "${train_test_split.dataset_id}",
            "frame_name": frame_name,
            "version": "${pipeline.dataset_version}",
            "postfix": postfix,
        },
        function_return=["dataset_id"],
        parents=["train_test_split"],
        execution_queue="services",
        packages=packages,
        cache_executed_step=True,
    )

pipe.start_locally(run_pipeline_steps_locally=False)
