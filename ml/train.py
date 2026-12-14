"""Train a weekly demand model on SageMaker and deploy it to a serverless endpoint.

Usage: python ml/train.py <daily_sales.csv>   (columns: date,product,quantity)
"""
import csv
import io
import json
import pathlib
import random
import sys
import time

import boto3
from botocore.exceptions import ClientError

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
from features import build_features, parse_csv, scale_of, weekly_series  # noqa: E402

REGION = "us-east-1"
IMAGE = "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1"
ROLE_NAME = "store-copilot-sagemaker-role"
ENDPOINT = "store-copilot-demand"
HOLDOUT_WEEKS = 6


def weekly_rows(path):
    """Return (weeks, rows) where each row is (week, units, history)."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        weeks, series = weekly_series(parse_csv(handle.read()))
    rows = [(weeks[i], units[i], units[:i])
            for units in series.values() for i in range(4, len(weeks))]
    return weeks, rows


def steady_rows(weeks, products=60, seed=7):
    """Invented products that sell every week, so the model also learns regular demand.

    The real history is mostly intermittent. These rows are used for training and
    validation only: the test weeks in evaluate.py are always real sales.
    """
    rng = random.Random(seed)
    rows = []
    for _ in range(products):
        level, noise = rng.uniform(5, 100), rng.uniform(0.05, 0.35)
        series = [max(0, round(rng.gauss(level, level * noise))) for _ in weeks]
        rows += [(weeks[i], series[i], series[:i]) for i in range(4, len(weeks))]
    return rows


def to_csv(rows):
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(
        [units / scale_of(history), *build_features(week, history)] for week, units, history in rows)
    return buffer.getvalue().encode()


def ensure_role(iam):
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    try:
        arn = iam.create_role(RoleName=ROLE_NAME, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
        iam.attach_role_policy(RoleName=ROLE_NAME, PolicyArn="arn:aws:iam::aws:policy/AmazonSageMakerFullAccess")
        time.sleep(20)  # IAM propagation
        return arn
    except iam.exceptions.EntityAlreadyExistsException:
        return iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]


def ensure_bucket(s3, name):
    try:
        s3.head_bucket(Bucket=name)
    except ClientError:
        s3.create_bucket(Bucket=name)
    s3.put_public_access_block(Bucket=name, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True,
        "BlockPublicPolicy": True, "RestrictPublicBuckets": True})


def main(path):
    session = boto3.Session(region_name=REGION)
    sm, s3, iam = session.client("sagemaker"), session.client("s3"), session.client("iam")
    account = session.client("sts").get_caller_identity()["Account"]
    bucket = f"store-copilot-sagemaker-{account}"

    weeks, rows = weekly_rows(path)
    cutoff = weeks[-HOLDOUT_WEEKS]
    test_rows = sum(row[0] >= cutoff for row in rows)
    rows = rows + steady_rows(weeks)
    validation_cutoff = weeks[-2 * HOLDOUT_WEEKS]
    train = [row for row in rows if row[0] < validation_cutoff]
    validation = [row for row in rows if validation_cutoff <= row[0] < cutoff]
    holdout = [row for row in rows if row[0] >= cutoff]
    print(f"weeks={len(weeks)} train_rows={len(train)} validation_rows={len(validation)} holdout_rows={test_rows}", flush=True)

    role = ensure_role(iam)
    ensure_bucket(s3, bucket)
    s3.put_object(Bucket=bucket, Key="data/train/train.csv", Body=to_csv(train))
    s3.put_object(Bucket=bucket, Key="data/validation/validation.csv", Body=to_csv(validation))

    name = f"store-copilot-{int(time.time())}"
    channels = [{"ChannelName": channel, "ContentType": "text/csv", "DataSource": {"S3DataSource": {
        "S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/data/{channel}/",
        "S3DataDistributionType": "FullyReplicated"}}} for channel in ("train", "validation")]
    sm.create_training_job(
        TrainingJobName=name,
        AlgorithmSpecification={"TrainingImage": IMAGE, "TrainingInputMode": "File"},
        RoleArn=role,
        InputDataConfig=channels,
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/models/"},
        ResourceConfig={"InstanceType": "ml.g5.xlarge", "InstanceCount": 1, "VolumeSizeInGB": 5},
        StoppingCondition={"MaxRuntimeInSeconds": 900},
        HyperParameters={"objective": "reg:tweedie", "num_round": "300", "eta": "0.05", "max_depth": "4",
                         "subsample": "0.8", "tree_method": "hist", "eval_metric": "mae",
                         "early_stopping_rounds": "30"},
    )
    print(f"training job {name} started", flush=True)
    sm.get_waiter("training_job_completed_or_stopped").wait(TrainingJobName=name)
    job = sm.describe_training_job(TrainingJobName=name)
    if job["TrainingJobStatus"] != "Completed":
        sys.exit(f"training failed: {job.get('FailureReason', job['TrainingJobStatus'])}")
    print(f"trained, billable seconds={job.get('BillableTimeInSeconds')}", flush=True)

    sm.create_model(ModelName=name, ExecutionRoleArn=role, PrimaryContainer={
        "Image": IMAGE, "ModelDataUrl": job["ModelArtifacts"]["S3ModelArtifacts"]})
    sm.create_endpoint_config(EndpointConfigName=name, ProductionVariants=[{
        "VariantName": "main", "ModelName": name,
        "ServerlessConfig": {"MemorySizeInMB": 2048, "MaxConcurrency": 2}}])
    try:
        sm.create_endpoint(EndpointName=ENDPOINT, EndpointConfigName=name)
    except ClientError as error:
        if "existing" not in str(error):
            raise
        sm.update_endpoint(EndpointName=ENDPOINT, EndpointConfigName=name)
    sm.get_waiter("endpoint_in_service").wait(EndpointName=ENDPOINT)
    print("endpoint in service", flush=True)



if __name__ == "__main__":
    main(sys.argv[1])
