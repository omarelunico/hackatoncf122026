"""Deploy the Lambda, the HTTP API and the web app. Safe to run again.

Usage: python backend/deploy.py <daily_sales.csv>
"""
import io
import json
import pathlib
import sys
import time
import urllib.request
import zipfile
from datetime import timedelta

import boto3

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from train import ENDPOINT, REGION  # noqa: E402
from features import build_features, parse_csv, scale_of, weekly_series  # noqa: E402

NAME = "store-copilot"
MODEL_ID = "us.amazon.nova-micro-v1:0"
SHOWN_PRODUCTS = 10
ROUTES = ("GET /forecast", "POST /plan", "POST /upload")

session = boto3.Session(region_name=REGION)
account = session.client("sts").get_caller_identity()["Account"]


def build_data(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        weeks, series = weekly_series(parse_csv(handle.read()))
    target = weeks[-1] + timedelta(weeks=1)
    shown = sorted(series, key=lambda name: (len(name), name))[:SHOWN_PRODUCTS]  # product_02 before product_10
    # optional display names, kept out of the repository; they follow the ranking of the extraction
    labels_file = pathlib.Path(path).with_name("labels.json")
    labels = json.loads(labels_file.read_text(encoding="utf-8")) if labels_file.exists() else {}
    return {"target_week": target.isoformat(), "products": [
        {"product": name, "name": labels.get(name, name.replace("product_", "Producto ")), "history": series[name][-8:], "features": build_features(target, series[name]), "scale": scale_of(series[name])}
        for name in shown]}


def ensure_role():
    iam = session.client("iam")
    role_name = f"{NAME}-lambda-role"
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]}
    created = True
    try:
        arn = iam.create_role(RoleName=role_name, AssumeRolePolicyDocument=json.dumps(trust))["Role"]["Arn"]
    except iam.exceptions.EntityAlreadyExistsException:
        arn, created = iam.get_role(RoleName=role_name)["Role"]["Arn"], False
    iam.attach_role_policy(RoleName=role_name,
                           PolicyArn="arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole")
    model = MODEL_ID.removeprefix("us.")
    iam.put_role_policy(RoleName=role_name, PolicyName="invoke-models", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": "sagemaker:InvokeEndpoint",
             "Resource": f"arn:aws:sagemaker:{REGION}:{account}:endpoint/{ENDPOINT}"},
            {"Effect": "Allow", "Action": "bedrock:InvokeModel", "Resource": [
                f"arn:aws:bedrock:{REGION}:{account}:inference-profile/{MODEL_ID}",
                f"arn:aws:bedrock:*::foundation-model/{model}"]}]}))
    if created:
        time.sleep(15)  # IAM propagation
    return arn


def deploy_lambda(data, role):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.write(ROOT / "backend" / "handler.py", "handler.py")
        archive.write(ROOT / "backend" / "features.py", "features.py")
        info = zipfile.ZipInfo("data.json")
        info.external_attr = 0o644 << 16
        archive.writestr(info, json.dumps(data))
    client = session.client("lambda")
    settings = {"Role": role, "Handler": "handler.handler", "Runtime": "python3.13", "Timeout": 29,
                "MemorySize": 256, "Environment": {"Variables": {"ENDPOINT_NAME": ENDPOINT, "MODEL_ID": MODEL_ID}}}
    try:
        arn = client.create_function(FunctionName=NAME, Code={"ZipFile": buffer.getvalue()}, **settings)["FunctionArn"]
        client.get_waiter("function_active_v2").wait(FunctionName=NAME)
    except client.exceptions.ResourceConflictException:
        client.update_function_configuration(FunctionName=NAME, **settings)
        client.get_waiter("function_updated_v2").wait(FunctionName=NAME)
        arn = client.update_function_code(FunctionName=NAME, ZipFile=buffer.getvalue())["FunctionArn"]
        client.get_waiter("function_updated_v2").wait(FunctionName=NAME)
    return arn


def ensure_amplify():
    client = session.client("amplify")
    app = next((a for a in client.list_apps()["apps"] if a["name"] == NAME), None)
    if not app:
        app = client.create_app(name=NAME)["app"]
        client.create_branch(appId=app["appId"], branchName="main")
    return app["appId"], f"https://main.{app['defaultDomain']}"


def ensure_api(function_arn, origin):
    api = session.client("apigatewayv2")
    cors = {"AllowOrigins": [origin], "AllowMethods": ["GET", "POST"], "AllowHeaders": ["content-type"]}
    found = next((a for a in api.get_apis()["Items"] if a["Name"] == NAME), None)
    if found:
        api.update_api(ApiId=found["ApiId"], CorsConfiguration=cors)
        existing = {route["RouteKey"]: route for route in api.get_routes(ApiId=found["ApiId"])["Items"]}
        for route in ROUTES:
            if route not in existing:
                api.create_route(ApiId=found["ApiId"], RouteKey=route, Target=existing["POST /plan"]["Target"])
        return found["ApiId"], found["ApiEndpoint"]
    created = api.create_api(Name=NAME, ProtocolType="HTTP", CorsConfiguration=cors)
    api_id = created["ApiId"]
    integration = api.create_integration(
        ApiId=api_id, IntegrationType="AWS_PROXY", IntegrationUri=function_arn, PayloadFormatVersion="2.0")
    for route in ROUTES:
        api.create_route(ApiId=api_id, RouteKey=route, Target=f"integrations/{integration['IntegrationId']}")
    # throttling caps the cost of a public URL
    api.create_stage(ApiId=api_id, StageName="$default", AutoDeploy=True,
                     DefaultRouteSettings={"ThrottlingRateLimit": 2, "ThrottlingBurstLimit": 5})
    session.client("lambda").add_permission(
        FunctionName=NAME, StatementId=f"api-{api_id}", Action="lambda:InvokeFunction",
        Principal="apigateway.amazonaws.com",
        SourceArn=f"arn:aws:execute-api:{REGION}:{account}:{api_id}/*/*")
    return api_id, created["ApiEndpoint"]


def publish_web(app_id, api_url):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.write(ROOT / "frontend" / "index.html", "index.html")
        archive.write(ROOT / "frontend" / "ejemplo.csv", "ejemplo.csv")
        archive.writestr("config.js", f"window.API_URL = {json.dumps(api_url)};\n")
    client = session.client("amplify")
    deployment = client.create_deployment(appId=app_id, branchName="main")
    request = urllib.request.Request(deployment["zipUploadUrl"], data=buffer.getvalue(), method="PUT",
                                     headers={"Content-Type": "application/zip"})
    urllib.request.urlopen(request, timeout=60)
    client.start_deployment(appId=app_id, branchName="main", jobId=deployment["jobId"])
    while True:
        status = client.get_job(appId=app_id, branchName="main", jobId=deployment["jobId"])["job"]["summary"]["status"]
        if status in ("SUCCEED", "FAILED", "CANCELLED"):
            return status
        time.sleep(5)


def main(path):
    data = build_data(path)
    print(f"forecast week {data['target_week']}, {len(data['products'])} products", flush=True)
    function_arn = deploy_lambda(data, ensure_role())
    print("lambda ready", flush=True)
    app_id, web_url = ensure_amplify()
    _, api_url = ensure_api(function_arn, web_url)
    print(f"api {api_url}", flush=True)
    print(f"web {publish_web(app_id, api_url)} {web_url}")


if __name__ == "__main__":
    main(sys.argv[1])
