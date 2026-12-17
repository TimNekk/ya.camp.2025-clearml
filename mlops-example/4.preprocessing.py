import re


class Preprocess:
    def preprocess(
        self,
        body: dict,
        state: dict,
        collect_custom_statistics_fn=None,
    ):
        text = body["text"]

        words = re.findall(r"[a-z]+", text.lower())

        return [" ".join(words)]

    def postprocess(
        self,
        data,
        state: dict,
        collect_custom_statistics_fn=None,
    ) -> dict:
        prediction = int(data[0])

        return {
            "prediction": prediction,
            "sentiment": (
                "positive" if prediction == 2 else "negative"
            ),
        }