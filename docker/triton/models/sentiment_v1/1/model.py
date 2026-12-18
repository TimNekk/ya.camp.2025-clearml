import json
import re

import joblib
import numpy as np
import triton_python_backend_utils as pb_utils

from clearml import InputModel


class TritonPythonModel:

    def initialize(self, args):
        config = json.loads(args["model_config"])

        model_id = config["parameters"]["MODEL_ID"]["string_value"].strip()
        if not model_id:
            raise ValueError("MODEL_ID must be configured")

        print(f"Loading ClearML model: {model_id}", flush=True)

        model = InputModel(model_id=model_id)
        model_path = model.get_local_copy(raise_on_error=True)

        self.model = joblib.load(model_path)

        features = len(self.model.named_steps["tfidf"].vocabulary_)
        print(f"{args['model_name']}: loaded {model_id}, features={features}", flush=True)

    def execute(self, requests):
        responses = []

        for request in requests:
            try:
                tensor = pb_utils.get_input_tensor_by_name(
                    request, "TEXT"
                )

                text = bytes(
                    tensor.as_numpy().tolist()
                ).decode("utf-8")

                words = re.findall(r"[a-z]+", text.lower())
                processed_text = " ".join(words)

                prediction = self.model.predict(
                    [processed_text]
                )

                output = pb_utils.Tensor(
                    "PREDICTION",
                    np.asarray(prediction, dtype=np.int64),
                )

                response = pb_utils.InferenceResponse(
                    output_tensors=[output]
                )

            except Exception as error:
                response = pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(str(error))
                )

            responses.append(response)

        return responses

    def finalize(self):
        print("Model unloaded", flush=True)
