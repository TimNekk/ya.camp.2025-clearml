"""Check experiment tracking on toy reviews before importing Amazon Reviews."""

from clearml import Task
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

task = Task.init(
    project_name="Amazon reviews",
    task_name="Tracking demo - toy reviews",
    task_type=Task.TaskTypes.training,
    reuse_last_task_id=False,
)
params = task.connect({"alpha": 1.0, "max_features": 100})

train_reviews = ["great quality", "love this product", "poor quality", "hate this product"]
train_labels = ["positive", "positive", "negative", "negative"]
test_reviews = ["great product", "poor product", "love it", "not great"]
test_labels = ["positive", "negative", "positive", "negative"]

model = make_pipeline(
    TfidfVectorizer(max_features=params["max_features"]),
    MultinomialNB(alpha=params["alpha"]),
)
model.fit(train_reviews, train_labels)
predictions = model.predict(test_reviews)
for review, expected, predicted in zip(test_reviews, test_labels, predictions):
    print(f"{review!r}: expected={expected}, predicted={predicted}")

accuracy = sum(predictions == test_labels) / len(test_labels)
print(f"Accuracy on {len(test_reviews)} toy reviews: {accuracy:.0%}")
task.get_logger().report_scalar("Accuracy", "test", value=float(accuracy), iteration=0)
task.close()
