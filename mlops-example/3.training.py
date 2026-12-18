from clearml import PipelineController, Task


def train_model(max_features):
    from pathlib import Path

    import joblib
    import pandas as pd
    import polars as pl
    from clearml import Dataset, Task, OutputModel
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
    )
    from sklearn.naive_bayes import BernoulliNB
    from sklearn.pipeline import Pipeline

    task = Task.current_task()
    logger = task.get_logger()

    # Получаем подготовленные датасеты
    train_dataset = Dataset.get(
        dataset_project="Amazon reviews demo",
        dataset_name="Amazon reviews demo dataset",
        dataset_version="1.1.2",
    )

    test_dataset = Dataset.get(
        dataset_project="Amazon reviews demo",
        dataset_name="Amazon reviews demo dataset",
        dataset_version="1.1.3",
    )

    train_path = Path(train_dataset.get_local_copy())
    test_path = Path(test_dataset.get_local_copy())

    train_df = pl.read_parquet(
        train_path / "processed_train.parquet"
    )

    test_df = pl.read_parquet(
        test_path / "processed_test.parquet"
    )

    # Подготавливаем признаки и правильные ответы
    train_x = train_df["corpus"].list.join(" ").to_list()
    train_y = train_df["Polarity"].to_list()

    test_x = test_df["corpus"].list.join(" ").to_list()
    test_y = test_df["Polarity"].to_list()

    print(f"Train size: {len(train_x)}")
    print(f"Test size: {len(test_x)}")

    # Создаём модель
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=int(max_features)
        )),
        ("classifier", BernoulliNB()),
    ])

    # Обучаем модель
    model.fit(train_x, train_y)

    # Получаем предсказания
    predictions = model.predict(test_x)

    # Вычисляем метрики
    accuracy = accuracy_score(test_y, predictions)
    f1 = f1_score(test_y, predictions, average="macro")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1: {f1:.4f}")

    # Логируем метрики
    logger.report_scalar(
        title="Accuracy",
        series="test",
        value=float(accuracy),
        iteration=0,
    )

    logger.report_scalar(
        title="F1",
        series="test",
        value=float(f1),
        iteration=0,
    )

    # Логируем матрицу ошибок
    logger.report_confusion_matrix(
        title="Confusion Matrix",
        series="test",
        matrix=confusion_matrix(
            test_y, predictions, labels=[1, 2]
        ),
        xaxis="Predicted",
        yaxis="Actual",
        xlabels=["Negative", "Positive"],
        ylabels=["Negative", "Positive"],
    )

    # Логируем подробный отчёт
    report = pd.DataFrame(
        classification_report(
            test_y,
            predictions,
            output_dict=True,
            zero_division=0,
        )
    ).T

    logger.report_table(
        title="Classification Report",
        series="test",
        table_plot=report,
    )

    # Логируем примеры предсказаний
    samples = pd.DataFrame({
        "Review": test_df["Review"].head(20).to_list(),
        "Actual": test_y[:20],
        "Predicted": predictions[:20],
    })

    logger.report_table(
        title="Prediction Samples",
        series="test",
        table_plot=samples,
    )

    # Сохраняем модель
    joblib.dump(model, "model.pkl", compress=True)

    output_model = OutputModel(
        task=task,
        name=f"Amazon Reviews TF-IDF {max_features}",
        framework="scikit-learn",
    )

    output_model.update_weights(
        weights_filename="model.pkl"
    )

    return float(accuracy)


pipe = PipelineController(
    name="Amazon Reviews Training",
    project="Amazon reviews demo",
    version="1.0.0",
    output_uri=True,
)

packages = [
    "clearml==2.4.1",
    "polars>=1.31,<2",
    "pandas>=2.3,<3",
    "pyarrow>=20,<21",
    "numpy==1.26.4",
    "scikit-learn==1.2.2",
    "joblib",
    "plotly>=6,<7",
]

for max_features in [1000, 10000]:
    pipe.add_function_step(
        name=f"train_{max_features}",
        function=train_model,
        function_kwargs={
            "max_features": max_features,
        },
        function_return=["accuracy"],
        task_type=Task.TaskTypes.training,
        execution_queue="default",
        packages=packages,
        output_uri=True,
    )

pipe.start_locally(run_pipeline_steps_locally=False)