import numpy as np


class Preprocess:
    def preprocess(
        self,
        body: dict,
        state: dict,
        collect_custom_statistics_fn=None,
    ):
        text = body["text"]

        return np.array(
            list(text.encode("utf-8")),
            dtype=np.int32,
        )

    def postprocess(
        self,
        data,
        state: dict,
        collect_custom_statistics_fn=None,
    ):
        prediction = int(data.flatten()[0])

        return {
            "prediction": prediction,
            "sentiment": (
                "positive" if prediction == 2 else "negative"
            ),
        }