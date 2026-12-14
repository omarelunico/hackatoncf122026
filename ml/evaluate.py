"""Compare the deployed model with simple baselines on the last unseen weeks.

Usage: python ml/evaluate.py <daily_sales.csv>
"""
import sys
import time

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from train import ENDPOINT, HOLDOUT_WEEKS, REGION, weekly_rows
from features import build_features, scale_of


def predict(runtime, rows, attempts=4):
    body = "\n".join(",".join(map(str, build_features(week, history))) for week, _, history in rows)
    for attempt in range(1, attempts + 1):
        try:
            response = runtime.invoke_endpoint(EndpointName=ENDPOINT, ContentType="text/csv", Body=body)
            text = response["Body"].read().decode()
            ratios = [float(value) for value in text.replace("\n", ",").split(",") if value.strip()]
            return [ratio * scale_of(history) for ratio, (_, _, history) in zip(ratios, rows)]
        except ClientError as error:  # serverless cold start
            if attempt == attempts:
                raise
            print(f"attempt {attempt} failed: {error.response['Error']['Code']}", flush=True)
            time.sleep(15)


def main(path):
    weeks, rows = weekly_rows(path)
    holdout = [row for row in rows if row[0] >= weeks[-HOLDOUT_WEEKS]]
    runtime = boto3.client("sagemaker-runtime", region_name=REGION, config=Config(read_timeout=70))
    predictions = predict(runtime, holdout)
    actual = [target for _, target, _ in holdout]
    guarded = [min(value, max(history[-4:])) for value, (_, _, history) in zip(predictions, holdout)]
    candidates = (("model", predictions),
                  ("model_capped_by_recent_sales", guarded),
                  ("baseline_4w_average", [sum(history[-4:]) / 4 for _, _, history in holdout]),
                  ("always_zero", [0] * len(actual)))
    for label, values in candidates:
        mae = sum(abs(a - v) for a, v in zip(actual, values)) / len(actual)
        print(f"{label}: MAE={mae:.3f} predicted/actual units={sum(values) / sum(actual):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
