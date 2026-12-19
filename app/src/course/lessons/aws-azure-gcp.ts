// 16 · AWS / Azure / GCP: the AI services of the three big clouds. A service map,
// Amazon Bedrock's Converse API, SageMaker endpoints with variants and
// autoscaling, Azure OpenAI deployments and Entra ID, Gemini on Vertex AI,
// keyless workload identity and least privilege, quotas and retries, data
// residency and private networking, cost options, and a failover layer.
// The real boto3, openai and google-genai SDKs build, sign and send each request;
// only the network is replaced by local handlers that return sample replies.
// SageMaker, IAM and STS run against moto, a local AWS stand-in. Prices, quotas,
// the team scores and the deployment configs are examples, not quotes.
//
import { lineOf } from '../lines';
import type { Lesson } from '../types';
import { callout, code as codeBox, col, output, row, table, type Tone } from '../views';

// ---------------------------------------------------------------- snippets + real outputs
const PY_MAP = String.raw`# 1. The same AI building blocks on AWS, Azure and Google Cloud
SERVICE_MAP = {                     # need: (AWS, Azure, Google Cloud)
    'GPU virtual machines':    ('EC2 P5 / G6', 'ND H100 v5 / NV', 'Compute Engine A3 / G2'),
    'managed Kubernetes':      ('EKS', 'AKS', 'GKE'),
    'object storage':          ('S3', 'Blob Storage', 'Cloud Storage'),
    'ML platform':             ('SageMaker AI', 'Azure Machine Learning', 'Vertex AI'),
    'foundation-model API':    ('Bedrock', 'Azure OpenAI in Foundry', 'Gemini on Vertex AI'),
    'vector search':           ('OpenSearch / S3 Vectors', 'Azure AI Search', 'Vertex AI Vector Search'),
    'serverless containers':   ('Lambda / App Runner', 'Container Apps', 'Cloud Run'),
    'secrets':                 ('Secrets Manager', 'Key Vault', 'Secret Manager'),
    'monitoring':              ('CloudWatch', 'Azure Monitor', 'Cloud Monitoring'),
    'custom AI chips':         ('Trainium / Inferentia', '(GPUs mainly)', 'TPU'),
}
for need, (aws, az, gcp) in SERVICE_MAP.items():
    print('%-22s %-24s %-24s %s' % (need, aws, az, gcp))
# a simple way to choose: score what matters to this team (weights and scores are an example, not a ranking)
weights = {'data already there': 5, 'models you need': 4, 'team skills': 3, 'credits and discounts': 2}
scores = {'AWS': {'data already there': 5, 'models you need': 4, 'team skills': 4, 'credits and discounts': 2},
          'Azure': {'data already there': 2, 'models you need': 5, 'team skills': 2, 'credits and discounts': 4},
          'Google Cloud': {'data already there': 1, 'models you need': 4, 'team skills': 2, 'credits and discounts': 5}}
total = {c: sum(weights[k] * v for k, v in s.items()) for c, s in scores.items()}
print('example team score:', total, '-> start with', max(total, key=total.get), 'where the data already lives')`;
const OUT_MAP = String.raw`GPU virtual machines   EC2 P5 / G6              ND H100 v5 / NV          Compute Engine A3 / G2
managed Kubernetes     EKS                      AKS                      GKE
object storage         S3                       Blob Storage             Cloud Storage
ML platform            SageMaker AI             Azure Machine Learning   Vertex AI
foundation-model API   Bedrock                  Azure OpenAI in Foundry  Gemini on Vertex AI
vector search          OpenSearch / S3 Vectors  Azure AI Search          Vertex AI Vector Search
serverless containers  Lambda / App Runner      Container Apps           Cloud Run
secrets                Secrets Manager          Key Vault                Secret Manager
monitoring             CloudWatch               Azure Monitor            Cloud Monitoring
custom AI chips        Trainium / Inferentia    (GPUs mainly)            TPU
example team score: {'AWS': 57, 'Azure': 44, 'Google Cloud': 37} -> start with AWS where the data already lives`;
const PY_BR = String.raw`# 2. Amazon Bedrock: one Converse API for many models (real boto3; the network call is intercepted)
import os, json, boto3
from botocore.awsrequest import AWSResponse
os.environ.update(AWS_ACCESS_KEY_ID='AKIA' + 'EXAMPLEKEY', AWS_SECRET_ACCESS_KEY='x' * 40, AWS_DEFAULT_REGION='us-east-1')
class _Raw:
    def __init__(self, b): self.b = b
    def stream(self, **kw): yield self.b
    def read(self, *a): return self.b
sent = []
def bedrock_wire(request, **kw):        # stands in for AWS: records the signed request and returns a Converse response
    sent.append(request)
    reply = {'output': {'message': {'role': 'assistant', 'content': [{'text': 'Your order ships on Monday.'}]}}, 'stopReason': 'end_turn',
             'usage': {'inputTokens': 412, 'outputTokens': 9, 'totalTokens': 421}, 'metrics': {'latencyMs': 380}}
    return AWSResponse(request.url, 200, {'content-type': 'application/json'}, _Raw(json.dumps(reply).encode()))
bedrock = boto3.client('bedrock-runtime', region_name='us-east-1')
bedrock.meta.events.register('before-send.bedrock-runtime.*', bedrock_wire)
resp = bedrock.converse(modelId='us.amazon.nova-lite-v1:0',               # 'us.' = cross-Region inference profile
                        system=[{'text': 'You answer questions about orders.'}],
                        messages=[{'role': 'user', 'content': [{'text': 'When does order 1042 ship?'}]}],
                        inferenceConfig={'maxTokens': 200, 'temperature': 0.2})
print('answer:', resp['output']['message']['content'][0]['text'], '| usage', resp['usage'])
req = sent[0]; auth = req.headers['Authorization']; auth = auth.decode() if isinstance(auth, bytes) else auth
print('sent:', req.method, req.url)
print('signed with SigV4:', auth.split(',')[0])
try:
    bedrock.converse(modelId='us.amazon.nova-lite-v1:0', messages=[{'role': 'user', 'content': 'plain string'}])
except Exception as e:
    print('caught before sending:', type(e).__name__, '- content must be a list of blocks')
print('switching model = changing modelId only; the request and response shapes stay the same')`;
const OUT_BR = String.raw`answer: Your order ships on Monday. | usage {'inputTokens': 412, 'outputTokens': 9, 'totalTokens': 421}
sent: POST https://bedrock-runtime.us-east-1.amazonaws.com/model/us.amazon.nova-lite-v1%3A0/converse
signed with SigV4: AWS4-HMAC-SHA256 Credential=AKIAEXAMPLEKEY/20261219/us-east-1/bedrock/aws4_request
caught before sending: ParamValidationError - content must be a list of blocks
switching model = changing modelId only; the request and response shapes stay the same`;
const PY_SM = String.raw`# 3. SageMaker AI: your own model behind a managed endpoint (real boto3 against moto, a local AWS stand-in)
import json, boto3, requests
from moto import mock_aws
with mock_aws():
    iam = boto3.client('iam')
    trust = {'Version': '2012-10-17', 'Statement': [{'Effect': 'Allow', 'Principal': {'Service': 'sagemaker.amazonaws.com'}, 'Action': 'sts:AssumeRole'}]}
    exec_role = iam.create_role(RoleName='risk-sagemaker-exec', AssumeRolePolicyDocument=json.dumps(trust))['Role']['Arn']
    sm = boto3.client('sagemaker')
    for v in ('v1', 'v2'):          # a model = container image + weights in S3 + the role it runs as
        sm.create_model(ModelName='risk-' + v, ExecutionRoleArn=exec_role,
                        PrimaryContainer={'Image': '123456789012.dkr.ecr.us-east-1.amazonaws.com/risk:' + v, 'ModelDataUrl': 's3://acme-models/risk/%s/model.tar.gz' % v})
    sm.create_endpoint_config(EndpointConfigName='risk-cfg-1', ProductionVariants=[
        {'VariantName': 'current', 'ModelName': 'risk-v1', 'InstanceType': 'ml.m5.large', 'InitialInstanceCount': 2, 'InitialVariantWeight': 0.9},
        {'VariantName': 'canary', 'ModelName': 'risk-v2', 'InstanceType': 'ml.m5.large', 'InitialInstanceCount': 1, 'InitialVariantWeight': 0.1}])
    sm.create_endpoint(EndpointName='risk', EndpointConfigName='risk-cfg-1')
    ep = sm.describe_endpoint(EndpointName='risk')
    print('endpoint', ep['EndpointName'], ep['EndpointStatus'], '| variants:',
          [(v['VariantName'], v['InitialVariantWeight']) for v in sm.describe_endpoint_config(EndpointConfigName='risk-cfg-1')['ProductionVariants']])
    scaling = boto3.client('application-autoscaling')
    scaling.register_scalable_target(ServiceNamespace='sagemaker', ResourceId='endpoint/risk/variant/current',
                                     ScalableDimension='sagemaker:variant:DesiredInstanceCount', MinCapacity=2, MaxCapacity=8)
    scaling.put_scaling_policy(PolicyName='invocations-per-instance', ServiceNamespace='sagemaker', ResourceId='endpoint/risk/variant/current',
        ScalableDimension='sagemaker:variant:DesiredInstanceCount', PolicyType='TargetTrackingScaling',
        TargetTrackingScalingPolicyConfiguration={'TargetValue': 70.0, 'PredefinedMetricSpecification': {'PredefinedMetricType': 'SageMakerVariantInvocationsPerInstance'}})
    pol = scaling.describe_scaling_policies(ServiceNamespace='sagemaker')['ScalingPolicies'][0]
    print('autoscaling:', pol['PolicyName'], 'target', pol['TargetTrackingScalingPolicyConfiguration']['TargetValue'], '| 2 to 8 instances')
    requests.post('http://motoapi.amazonaws.com/moto-api/static/sagemaker/endpoint-results', json={'region': 'us-east-1',   # what the stand-in replies
        'results': [{'Body': json.dumps({'risk': 0.91}), 'ContentType': 'application/json', 'InvokedProductionVariant': 'current', 'CustomAttributes': ''}]})
    runtime = boto3.client('sagemaker-runtime')
    out = runtime.invoke_endpoint(EndpointName='risk', ContentType='application/json', Body=json.dumps({'features': [0.2] * 20}))
    print('invoke_endpoint ->', json.loads(out['Body'].read()), 'from variant', out['InvokedProductionVariant'])
    sm.create_endpoint_config(EndpointConfigName='risk-cfg-2', ProductionVariants=[
        {'VariantName': 'current', 'ModelName': 'risk-v2', 'InstanceType': 'ml.m5.large', 'InitialInstanceCount': 2, 'InitialVariantWeight': 1.0}])
    print('to promote v2: new config', [c['EndpointConfigName'] for c in sm.list_endpoint_configs()['EndpointConfigs']][-1],
          '+ update_endpoint; SageMaker shifts traffic blue/green and callers keep the same endpoint name')`;
const OUT_SM = String.raw`endpoint risk InService | variants: [('current', 0.9), ('canary', 0.1)]
autoscaling: invocations-per-instance target 70.0 | 2 to 8 instances
invoke_endpoint -> {'risk': 0.91} from variant current
to promote v2: new config risk-cfg-2 + update_endpoint; SageMaker shifts traffic blue/green and callers keep the same endpoint name`;
const PY_AZ = String.raw`# 4. Azure OpenAI in Microsoft Foundry: the real openai SDK, with the network replaced by a local handler
import httpx
from openai import AzureOpenAI, OpenAI
azure_calls = []
def azure_wire(req):
    azure_calls.append(req)
    return httpx.Response(200, json={'id': 'a1', 'object': 'chat.completion', 'created': 0, 'model': 'gpt-4.1-mini',
        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'Your order ships on Monday.'}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 398, 'completion_tokens': 9, 'total_tokens': 407}})
mock = httpx.Client(transport=httpx.MockTransport(azure_wire))
az = AzureOpenAI(azure_endpoint='https://acme-ai.openai.azure.com', api_key='not-a-real-' + 'key', api_version='2024-10-21', http_client=mock)
r = az.chat.completions.create(model='support-bot',          # on Azure, model = YOUR deployment name, not the model name
                               messages=[{'role': 'user', 'content': 'When does order 1042 ship?'}])
print('answer:', r.choices[0].message.content, '| tokens', r.usage.total_tokens)
print('URL:', azure_calls[-1].url)
print('auth header: api-key' if 'api-key' in azure_calls[-1].headers else 'no key')
keyless = AzureOpenAI(azure_endpoint='https://acme-ai.openai.azure.com', api_version='2024-10-21', http_client=mock,
                      azure_ad_token_provider=lambda: 'eyJ.entra-id.token')    # in production: DefaultAzureCredential, no key at all
keyless.chat.completions.create(model='support-bot', messages=[{'role': 'user', 'content': 'Hi'}])
print('with Entra ID:', azure_calls[-1].headers['authorization'][:13] + '...', '| api-key sent:', 'api-key' in azure_calls[-1].headers)
v1 = OpenAI(base_url='https://acme-ai.openai.azure.com/openai/v1/', api_key='not-a-real-' + 'key', http_client=mock)
v1.chat.completions.create(model='support-bot', messages=[{'role': 'user', 'content': 'Hi'}])
print('newer v1 API, plain OpenAI client:', azure_calls[-1].url)`;
const OUT_AZ = String.raw`answer: Your order ships on Monday. | tokens 407
URL: https://acme-ai.openai.azure.com/openai/deployments/support-bot/chat/completions?api-version=2024-10-21
auth header: api-key
with Entra ID: Bearer eyJ.en... | api-key sent: False
newer v1 API, plain OpenAI client: https://acme-ai.openai.azure.com/openai/v1/chat/completions`;
const PY_VX = String.raw`# 5. Gemini on Vertex AI: the real google-genai SDK, network replaced by a local handler
import httpx
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
gcp_calls = []
def gcp_wire(req):
    gcp_calls.append(req)
    return httpx.Response(200, json={'candidates': [{'content': {'role': 'model', 'parts': [{'text': 'Your order ships on Monday.'}]}, 'finishReason': 'STOP'}],
                                     'usageMetadata': {'promptTokenCount': 405, 'candidatesTokenCount': 8, 'totalTokenCount': 413}})
opts = types.HttpOptions(httpx_client=httpx.Client(transport=httpx.MockTransport(gcp_wire)))
vertex = genai.Client(vertexai=True, project='acme-ml', location='europe-west4', http_options=opts,
                      credentials=Credentials(token='ya29.short-lived'))       # in production: Application Default Credentials
g = vertex.models.generate_content(model='gemini-2.5-flash', contents='When does order 1042 ship?',
                                   config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=200))
print('answer:', g.text, '| tokens', g.usage_metadata.total_token_count)
print('URL:', gcp_calls[-1].url)
print('auth:', gcp_calls[-1].headers['authorization'][:10] + '...', '(short-lived OAuth token, project and region in the path)')
studio = genai.Client(api_key='not-a-real-' + 'key', http_options=opts)    # same SDK, Gemini Developer API instead of Vertex
studio.models.generate_content(model='gemini-2.5-flash', contents='Hi')
print('Developer API:', gcp_calls[-1].url.host, '| key header:', 'x-goog-api-key' in gcp_calls[-1].headers)`;
const OUT_VX = String.raw`answer: Your order ships on Monday. | tokens 413
URL: https://europe-west4-aiplatform.googleapis.com/v1beta1/projects/acme-ml/locations/europe-west4/publishers/google/models/gemini-2.5-flash:generateContent
auth: Bearer ya2... (short-lived OAuth token, project and region in the path)
Developer API: generativelanguage.googleapis.com | key header: True`;
const PY_ID = String.raw`# 6. Identity without keys: workload identity on each cloud (AWS part runs against moto)
import json, fnmatch, boto3
from moto import mock_aws
with mock_aws():
    iam6 = boto3.client('iam')
    oidc = iam6.create_open_id_connect_provider(Url='https://token.actions.githubusercontent.com', ClientIDList=['sts.amazonaws.com'], ThumbprintList=['0' * 40])['OpenIDConnectProviderArn']
    trust6 = {'Version': '2012-10-17', 'Statement': [{'Effect': 'Allow', 'Principal': {'Federated': oidc}, 'Action': 'sts:AssumeRoleWithWebIdentity',
              'Condition': {'StringEquals': {'token.actions.githubusercontent.com:sub': 'repo:acme/support-bot:ref:refs/heads/main'}}}]}
    deploy_role = iam6.create_role(RoleName='gha-deploy', AssumeRolePolicyDocument=json.dumps(trust6), MaxSessionDuration=3600)['Role']['Arn']
    creds = boto3.client('sts').assume_role_with_web_identity(RoleArn=deploy_role, RoleSessionName='gha-run-881', WebIdentityToken='eyJ.github-oidc.token', DurationSeconds=900)['Credentials']
    print('CI got temporary keys starting', creds['AccessKeyId'][:4], 'valid for 15 minutes; nothing stored in GitHub secrets')
least = {'Version': '2012-10-17', 'Statement': [{'Effect': 'Allow', 'Action': ['bedrock:InvokeModel', 'bedrock:InvokeModelWithResponseStream'],
         'Resource': ['arn:aws:bedrock:*::foundation-model/amazon.nova-lite-v1:0', 'arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.amazon.nova-lite-v1:0']}]}
def allowed(policy, action, resource):      # tiny evaluator: an explicit Allow must match both action and resource
    return any(fnmatch.fnmatch(action, a) and any(fnmatch.fnmatch(resource, r) for r in st['Resource'])
               for st in policy['Statement'] if st['Effect'] == 'Allow' for a in st['Action'])
for act, res in [('bedrock:InvokeModel', 'arn:aws:bedrock:us-west-2::foundation-model/amazon.nova-lite-v1:0'),
                 ('bedrock:InvokeModel', 'arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-premier-v1:0'),
                 ('bedrock:CreateModelCustomizationJob', 'arn:aws:bedrock:us-east-1:123456789012:model-customization-job/x')]:
    print('%-36s %-60s %s' % (act, res.split(':', 5)[-1][:60], 'ALLOW' if allowed(least, act, res) else 'DENY'))
for cloud, how in [('AWS', 'IAM role: instance profile, IRSA / EKS Pod Identity, OIDC federation for CI'),
                   ('Azure', 'managed identity + Entra ID roles (Cognitive Services OpenAI User), workload identity federation'),
                   ('Google Cloud', 'service account attached to the workload, Workload Identity Federation for CI and other clouds')]:
    print('%-13s %s' % (cloud, how))`;
const OUT_ID = String.raw`CI got temporary keys starting ASIA valid for 15 minutes; nothing stored in GitHub secrets
bedrock:InvokeModel                  foundation-model/amazon.nova-lite-v1:0                       ALLOW
bedrock:InvokeModel                  foundation-model/amazon.nova-premier-v1:0                    DENY
bedrock:CreateModelCustomizationJob  model-customization-job/x                                    DENY
AWS           IAM role: instance profile, IRSA / EKS Pod Identity, OIDC federation for CI
Azure         managed identity + Entra ID roles (Cognitive Services OpenAI User), workload identity federation
Google Cloud  service account attached to the workload, Workload Identity Federation for CI and other clouds`;
const PY_QUOTA = String.raw`# 7. Quotas, throttling and retries: what the real SDKs do on 429 (network replaced by local handlers)
import time, httpx, boto3
from botocore.config import Config
from openai import AzureOpenAI, RateLimitError
busy = {'left': 2}
def busy_wire(req):                         # the first two calls hit the deployment's tokens-per-minute limit
    if busy['left'] > 0:
        busy['left'] -= 1
        return httpx.Response(429, headers={'retry-after-ms': '400'}, json={'error': {'code': '429', 'message': 'Rate limit of tokens per minute exceeded'}})
    return azure_wire(req)
busy_client = httpx.Client(transport=httpx.MockTransport(busy_wire))
patient = AzureOpenAI(azure_endpoint='https://acme-ai.openai.azure.com', api_key='not-a-real-' + 'key', api_version='2024-10-21', http_client=busy_client, max_retries=3)
t7 = time.perf_counter(); n7 = len(azure_calls)
patient.chat.completions.create(model='support-bot', messages=[{'role': 'user', 'content': 'Hi'}])
print('openai SDK: 2 x 429, waited as retry-after-ms said, succeeded on attempt 3 in %.1f s' % (time.perf_counter() - t7))
busy['left'] = 1
impatient = AzureOpenAI(azure_endpoint='https://acme-ai.openai.azure.com', api_key='not-a-real-' + 'key', api_version='2024-10-21', http_client=busy_client, max_retries=0)
try: impatient.chat.completions.create(model='support-bot', messages=[{'role': 'user', 'content': 'Hi'}])
except RateLimitError as e: print('max_retries=0: RateLimitError straight to the caller, status', e.status_code)
tries = []
def throttled(request, **kw):               # Bedrock answers ThrottlingException twice
    tries.append(time.perf_counter())
    if len(tries) <= 2:
        return AWSResponse(request.url, 429, {'x-amzn-errortype': 'ThrottlingException:http://internal.amazon.com/coral/com.amazon.bedrock/'},
                           _Raw(b'{"message":"Too many requests, please wait before trying again."}'))
    return bedrock_wire(request)
careful = boto3.client('bedrock-runtime', config=Config(retries={'mode': 'adaptive', 'max_attempts': 5}))
careful.meta.events.register('before-send.bedrock-runtime.*', throttled)
careful.converse(modelId='us.amazon.nova-lite-v1:0', messages=[{'role': 'user', 'content': [{'text': 'Hi'}]}])
print('boto3 adaptive mode: %d attempts, backoff between them %s s' % (len(tries), [round(b - a, 2) for a, b in zip(tries, tries[1:])]))
tpm, per_req = 100_000, 1_500               # an example quota: 100K tokens per minute on one deployment
print('quota maths: {:,} tokens per minute / {:,} tokens per request = {} requests per minute'.format(tpm, per_req, tpm // per_req))`;
const OUT_QUOTA = String.raw`openai SDK: 2 x 429, waited as retry-after-ms said, succeeded on attempt 3 in 0.8 s
max_retries=0: RateLimitError straight to the caller, status 429
boto3 adaptive mode: 3 attempts, backoff between them [1.0, 2.3] s
quota maths: 100,000 tokens per minute / 1,500 tokens per request = 66 requests per minute`;
const PY_PRIV = String.raw`# 8. Data residency and private networking: check each deployment against the rules (example configs)
deployments = [
    {'name': 'eu-support (Bedrock)',   'cloud': 'AWS',   'region': 'eu-central-1', 'profile': 'eu.', 'private': 'VPC interface endpoint', 'cmk': True,  'prompt_logs': 'own S3, 30 days'},
    {'name': 'eu-support (Azure)',     'cloud': 'Azure', 'region': 'swedencentral', 'profile': 'Global Standard', 'private': None, 'cmk': True, 'prompt_logs': 'off'},
    {'name': 'eu-support (Vertex)',    'cloud': 'GCP',   'region': 'europe-west4', 'profile': 'regional', 'private': 'Private Service Connect', 'cmk': False, 'prompt_logs': 'own bucket, 400 days'},
]
EU = ('eu-', 'europe-', 'swedencentral', 'germanywestcentral', 'francecentral', 'westeurope', 'northeurope')
def residency_findings(d):
    out = []
    if not d['region'].startswith(EU): out.append('region outside the EU')
    if d['profile'] in ('Global Standard', 'global', 'global.'): out.append('global routing: requests may be processed outside the EU (use Data Zone EU or a regional deployment)')
    if not d['private']: out.append('reachable over the public internet (add a private endpoint, turn off public access)')
    if not d['cmk']: out.append('no customer-managed key for stored data')
    if 'days' in d['prompt_logs'] and int(d['prompt_logs'].split()[-2]) > 90: out.append('prompt logs kept %s, longer than the 90-day policy' % d['prompt_logs'].split(', ')[1])
    return out
for d in deployments:
    f = residency_findings(d)
    print('%-22s %s' % (d['name'], 'OK' if not f else '; '.join(f)))
print('private access by cloud: AWS PrivateLink (VPC endpoints) | Azure Private Endpoint | Google Private Service Connect')
print('check per model: which regions offer it, whether prompts are stored or used for training (all three say they do not use API prompts to train their models by default), and the provider’s abuse-monitoring retention')`;
const OUT_PRIV = String.raw`eu-support (Bedrock)   OK
eu-support (Azure)     global routing: requests may be processed outside the EU (use Data Zone EU or a regional deployment); reachable over the public internet (add a private endpoint, turn off public access)
eu-support (Vertex)    no customer-managed key for stored data; prompt logs kept 400 days, longer than the 90-day policy
private access by cloud: AWS PrivateLink (VPC endpoints) | Azure Private Endpoint | Google Private Service Connect
check per model: which regions offer it, whether prompts are stored or used for training (all three say they do not use API prompts to train their models by default), and the provider’s abuse-monitoring retention`;
const PY_COST = String.raw`# 9. Cost: pay per token, buy reserved capacity, or host your own model (example prices, not quotes)
in_tok, out_tok = 400, 150                        # one support answer
per_m_in, per_m_out = 0.06, 0.24                  # example on-demand prices per million tokens, in any currency
per_answer = (in_tok * per_m_in + out_tok * per_m_out) / 1e6
for daily in (10_000, 1_000_000, 20_000_000):
    on_demand = daily * per_answer * 30
    batch = on_demand * 0.5                       # batch jobs are often about half price, when an answer can wait hours
    reserved = 2 * 21.0 * 24 * 30                 # example: 2 model units of reserved throughput at 21 per hour
    selfhost = 3 * 2.5 * 24 * 30                  # example: 3 GPU instances at 2.5 per hour running your own small model
    print('{:>10,} answers/day: on-demand {:>9,.0f} | batch {:>9,.0f} | reserved {:>7,.0f} | self-hosted {:>6,.0f} per month'.format(daily, on_demand, batch, reserved, selfhost))
breakeven = 3 * 2.5 * 24 * 30 / (per_answer * 30)
print('self-hosting pays only above about {:,.0f} answers/day, and only if the small model is good enough and you can run it'.format(breakeven))
print('levers before switching: shorter prompts, prompt caching, a smaller model for easy questions, batch for offline work')`;
const OUT_COST = String.raw`    10,000 answers/day: on-demand        18 | batch         9 | reserved  30,240 | self-hosted  5,400 per month
 1,000,000 answers/day: on-demand     1,800 | batch       900 | reserved  30,240 | self-hosted  5,400 per month
20,000,000 answers/day: on-demand    36,000 | batch    18,000 | reserved  30,240 | self-hosted  5,400 per month
self-hosting pays only above about 3,000,000 answers/day, and only if the small model is good enough and you can run it
levers before switching: shorter prompts, prompt caching, a smaller model for easy questions, batch for offline work`;
const PY_MULTI = String.raw`# 10. One interface over three providers, with failover (the real SDK clients from parts 2, 4 and 5)
from botocore.exceptions import ClientError
def outage(request, **kw):                        # pretend the primary region is down
    return AWSResponse(request.url, 503, {'x-amzn-errortype': 'ServiceUnavailableException:'}, _Raw(b'{"message":"Service unavailable"}'))
down = boto3.client('bedrock-runtime', config=Config(retries={'mode': 'standard', 'max_attempts': 2}))
down.meta.events.register('before-send.bedrock-runtime.*', outage)
def ask_bedrock(client, q):
    r = client.converse(modelId='us.amazon.nova-lite-v1:0', messages=[{'role': 'user', 'content': [{'text': q}]}])
    return r['output']['message']['content'][0]['text'], r['usage']['totalTokens']
def ask_azure(q):
    r = az.chat.completions.create(model='support-bot', messages=[{'role': 'user', 'content': q}])
    return r.choices[0].message.content, r.usage.total_tokens
def ask_vertex(q):
    r = vertex.models.generate_content(model='gemini-2.5-flash', contents=q)
    return r.text, r.usage_metadata.total_token_count
providers = [('Bedrock (healthy)', lambda q: ask_bedrock(bedrock, q)), ('Azure OpenAI', ask_azure), ('Vertex AI', ask_vertex)]
for name, fn in providers:
    text, toks = fn('When does order 1042 ship?'); print('%-18s -> %s (%d tokens)' % (name, text, toks))
def ask_with_failover(q, chain):
    for name, fn in chain:
        try: return name, fn(q)[0]
        except (ClientError, RateLimitError) as e: print('  %s failed: %s, trying the next provider' % (name, e.__class__.__name__ if not isinstance(e, ClientError) else e.response['Error']['Code']))
    raise RuntimeError('all providers failed')
print('failover:', ask_with_failover('When does order 1042 ship?', [('Bedrock us-east-1', lambda q: ask_bedrock(down, q)), ('Azure OpenAI', ask_azure)]))
print('keep it thin: one request/response shape, prompts tested on each model, and evals before you switch traffic')`;
const OUT_MULTI = String.raw`Bedrock (healthy)  -> Your order ships on Monday. (421 tokens)
Azure OpenAI       -> Your order ships on Monday. (407 tokens)
Vertex AI          -> Your order ships on Monday. (413 tokens)
  Bedrock us-east-1 failed: ServiceUnavailableException, trying the next provider
failover: ('Azure OpenAI', 'Your order ships on Monday.')
keep it thin: one request/response shape, prompts tested on each model, and evals before you switch traffic`;
const CSP_PY_PRACTICE = String.raw`import math
# P1 2 million requests a month, 800 input and 200 output tokens each, at 0.06 and 0.24 per million tokens
per_req = (800 * 0.06 + 200 * 0.24) / 1e6
print('P1 monthly cost: %.0f (%.6f per request)' % (2_000_000 * per_req, per_req))
# P2 a deployment allows 240,000 tokens per minute; each request uses 2,000 tokens; peak is 300 requests per minute
rpm = 240_000 // 2_000
print('P2 one deployment: %d requests/min; peak needs %d deployments or regions' % (rpm, math.ceil(300 / rpm)))
# P3 exponential backoff without jitter: first wait 0.5 s, doubling, at most 4 attempts
waits = [0.5 * 2 ** i for i in range(3)]
print('P3 waits', waits, '-> worst extra delay %.1f s' % sum(waits))
# P4 canary at weight 0.1 on 50,000 requests a day, for 3 days
print('P4 canary requests: %d a day, %d over 3 days' % (50_000 * 0.1, 50_000 * 0.1 * 3))
# P5 3 GPU instances at 4 per hour for a month versus 0.00012 per answer on a managed API
monthly = 3 * 4 * 24 * 30
print('P5 self-hosted %d a month; break-even at %d answers a day' % (monthly, monthly / (0.00012 * 30)))`;
const CSP_OUT_PRACTICE = String.raw`P1 monthly cost: 192 (0.000096 per request)
P2 one deployment: 120 requests/min; peak needs 3 deployments or regions
P3 waits [0.5, 1.0, 2.0] -> worst extra delay 3.5 s
P4 canary requests: 5000 a day, 15000 over 3 days
P5 self-hosted 8640 a month; break-even at 2400000 answers a day`;

// ---------------------------------------------------------------- code panel
const PARTS = [
  ['service map', PY_MAP],
  ['Amazon Bedrock', PY_BR],
  ['SageMaker endpoints', PY_SM],
  ['Azure OpenAI', PY_AZ],
  ['Gemini on Vertex AI', PY_VX],
  ['workload identity', PY_ID],
  ['quotas and retries', PY_QUOTA],
  ['residency and private networking', PY_PRIV],
  ['cost options', PY_COST],
  ['portability and failover', PY_MULTI],
  ['practice: solutions', CSP_PY_PRACTICE],
];
const code = PARTS.map(([t, src], i) => `# ${i + 1}. ${t}\n${src}`).join('\n\n');
/** Code-panel lines of part k (1-based), header to last line. */
const part = (k: number): number[] => {
  const a = lineOf(code, `# ${k}. `);
  const b = k < PARTS.length ? lineOf(code, `# ${k + 1}. `) - 2 : code.split('\n').length;
  return Array.from({ length: b - a + 1 }, (_, i) => a + i);
};

// ---------------------------------------------------------------- interview and practice cards
/** A left-aligned card: a question or an exercise, then its answer. */
const card = (head: string, html: string, tone: Tone = '') =>
  `<p class="callout${tone ? ` t-${tone}` : ''}" style="text-align:left;align-self:stretch"><strong>${head}</strong><br>${html}</p>`;

const CSP_QA = [
  card('1. How do AI services map across AWS, Azure and Google Cloud?', 'The building blocks match: GPU VMs (EC2 P5, ND H100 v5, A3), managed Kubernetes (EKS, AKS, GKE), object storage (S3, Blob, Cloud Storage), an ML platform (SageMaker AI, Azure Machine Learning, Vertex AI) and a foundation-model API (Bedrock, Azure OpenAI in Foundry, Gemini on Vertex AI) (step 1). Pick mainly by where the data already lives, which models you need and what the team knows; the example team scored AWS 57, Azure 44, Google Cloud 37.'),
  card('2. What is Amazon Bedrock and its Converse API?', 'Bedrock is AWS’s managed service for foundation models from several providers. Converse is one request and response shape for all of them: messages of content blocks, a system prompt, inferenceConfig, and usage in the reply (step 2). Changing model means changing modelId. Requests are signed with SigV4 from an IAM identity, a us. or eu. prefix selects a cross-Region inference profile, and boto3 caught a malformed message before sending.'),
  card('3. When would you use SageMaker instead of Bedrock?', 'When you serve your own model: a container image plus weights in S3, run as an execution role (step 3). A SageMaker endpoint has production variants with traffic weights (0.9 current, 0.1 canary here), autoscaling on invocations per instance (target 70, 2 to 8 instances), and update_endpoint swaps to a new config with blue/green traffic shifting while the endpoint name stays the same. Bedrock is for hosted foundation models you call per token.'),
  card('4. What is different about Azure OpenAI?', 'You create a deployment of a model in a resource, and the model parameter in calls is that deployment name, which appears in the URL with an api-version (step 4). Authenticate with an api-key header or, better, an Entra ID token from a managed identity, which sends a Bearer header and no key. The newer v1 API lets the plain OpenAI client use base_url .../openai/v1/. Quotas are set per deployment in tokens per minute.'),
  card('5. How do you call Gemini on Vertex AI?', 'With the google-genai SDK and vertexai=True, a project and a location; calls go to a regional aiplatform.googleapis.com URL with the project and region in the path, authenticated by a short-lived OAuth token from Application Default Credentials (step 5). The same SDK with an API key talks to the Gemini Developer API instead, which is simpler but lacks Vertex’s IAM, regions and private networking.'),
  card('6. How do workloads authenticate to cloud AI services without keys?', 'With workload identity: an IAM role (instance profile, EKS Pod Identity, OIDC federation), an Azure managed identity, or a Google service account and Workload Identity Federation (step 6). GitHub Actions exchanged its OIDC token for AWS keys valid 15 minutes, with nothing stored in secrets. Grant least privilege: InvokeModel only on the models you use, so another model or a customisation job is denied.'),
  card('7. How do you handle rate limits on model APIs?', 'Know the quota (tokens and requests per minute per deployment or model), retry 429s with backoff and jitter and respect Retry-After headers, and cap the attempts (step 7). The openai SDK waited as retry-after-ms said and succeeded on attempt 3; with max_retries=0 the RateLimitError reached the caller. boto3’s adaptive mode retried Bedrock throttling with growing waits. For more capacity: more deployments or regions, cross-Region profiles, or reserved throughput.'),
  card('8. How do you meet data residency and privacy rules?', 'Deploy in the required region and avoid global routing (use EU-only profiles or Data Zone deployments), reach the service through PrivateLink, Private Endpoint or Private Service Connect with public access off, encrypt stored data with customer-managed keys, and keep logs only as long as policy allows (step 8). The checker flagged the Azure deployment for global routing and public access and the Vertex one for a missing key and 400-day logs.'),
  card('9. How do you compare costs across options?', 'Price per answer from tokens, then compare on-demand, batch (often about half price for work that can wait), reserved throughput and self-hosting at your volume (step 9). At 0.00006 per answer, self-hosting on 3 GPUs (5,400 a month) paid off only above about 3 million answers a day, and only if a small model is good enough. Cut tokens first: shorter prompts, caching, smaller models for easy questions.'),
  card('10. Should you build for several clouds?', 'Often one cloud is enough, but keep a thin interface over providers so you can fail over or switch (step 10). The same question went through Bedrock, Azure OpenAI and Vertex AI with one function each; when the primary returned ServiceUnavailable, the call failed over to Azure. Keep one request and response shape, test prompts on each model and run evals before moving traffic; do not hide real differences such as quotas and residency.'),
];

const CSP_PRACTICE_CARDS = [
  card('P1. Token cost', '2 million requests a month, 800 input and 200 output tokens each, at 0.06 and 0.24 per million tokens. What is the monthly cost?'),
  card('P2. Quotas', 'A deployment allows 240,000 tokens per minute and each request uses 2,000 tokens. How many requests per minute fit, and how many deployments for a peak of 300 per minute?'),
  card('P3. Backoff', 'Exponential backoff without jitter starts at 0.5 s and doubles, with at most 4 attempts. What is the worst extra delay?'),
  card('P4. Canary', 'A canary variant has weight 0.1 on an endpoint with 50,000 requests a day. How many requests does it see in 3 days?'),
  card('P5. Break-even', '3 GPU instances at 4 per hour run a month. A managed API costs 0.00012 per answer. At how many answers a day do they cost the same?'),
  card('Say it out loud', 'In one minute: “Our support bot must run in the EU on a cloud model API. How would you set it up on AWS, Azure or Google Cloud, securely and within quota?”', 'keep'),
];

// ---------------------------------------------------------------- views
export const lesson: Lesson = {
  id: '16-aws-azure-gcp',
  code,
  factsTitle: 'AWS / Azure / GCP',
  factsFoot: 'The three big clouds offer the same AI building blocks under different names. Bedrock, Azure OpenAI and Gemini on Vertex AI serve foundation models per token; SageMaker, Azure Machine Learning and Vertex AI host your own models on endpoints. Authenticate with workload identity instead of keys, grant least privilege, plan for quotas and 429 retries, keep data in the right region on private networks, compare on-demand, batch, reserved and self-hosted costs, and keep a thin layer so you can fail over.',
  steps: [
  {
    label: 'Service map',
    title: 'The same AI building blocks on AWS, Azure and Google Cloud, and how to choose',
    kind: 'Concept',
    body: [
      'AWS, Microsoft Azure and Google Cloud offer the same <strong>building blocks</strong> for AI under different names: GPU virtual machines, managed Kubernetes, object storage, an ML platform, a foundation-model API, vector search, serverless containers, secrets and monitoring (16 Cloud Computing covers the general ideas).',
      'The managed model APIs are <strong>Amazon Bedrock</strong>, <strong>Azure OpenAI in Microsoft Foundry</strong> and <strong>Gemini on Vertex AI</strong>. The platforms for your own models are <strong>SageMaker AI</strong>, <strong>Azure Machine Learning</strong> and <strong>Vertex AI</strong>. AWS also has Trainium and Inferentia chips and Google has TPUs.',
      'Choose mainly by <strong>where your data already lives</strong>, which models you need, what the team knows and any credits. With example weights, one team scored AWS 57, Azure 44 and Google Cloud 37, so it starts where its data is. Moving data between clouds costs money and adds risk.',
    ],
    example: { title: 'Choosing a cloud', steps: [
      'Where is the data today?',
      'Which models must you use?',
      'What does the team already run?',
      'Credits, contracts, compliance',
    ] },
    note: { title: 'In practice', text: 'Most companies use one main cloud and call one or two model APIs from it. Job posts ask for one of the three by name, so learn one deeply and map the rest with a table like this.' },
    plain: [
      { term: 'foundation-model API', means: 'Hosted large models billed per token.', everyday: 'Ordering from a restaurant instead of cooking.', ai: 'Bedrock, Azure OpenAI, Vertex.' },
      { term: 'ML platform', means: 'Managed training and hosting for your models.', everyday: 'A rented kitchen with staff.', ai: 'SageMaker AI.' },
      { term: 'service map', means: 'Matching names across clouds.', everyday: 'A phrasebook between languages.', ai: '10 needs.' },
    ],
    lines: part(1),
    facts: [
      { label: 'Model APIs', value: 'Bedrock, Azure OpenAI, Vertex' },
      { label: 'ML platforms', value: 'SageMaker, Azure ML, Vertex' },
      { label: 'Example scores', value: '57 / 44 / 37' },
      { label: 'Decides most', value: 'where the data lives', hot: true },
    ],
    view: () => row(
      table({ title: 'same need, three names', cols: ['AWS', 'Azure', 'Google Cloud'],
        rows: [['Bedrock', 'Azure OpenAI', 'Gemini on Vertex'], ['SageMaker AI', 'Azure ML', 'Vertex AI'], ['EKS', 'AKS', 'GKE'], ['S3', 'Blob Storage', 'Cloud Storage']],
        lead: (i) => ['model API', 'ML platform', 'Kubernetes', 'storage'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_MAP, 'python', 'service_map.py'), output(OUT_MAP, { title: 'Output', tone: (i) => (i === 4 ? 'keep' : i === 10 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Bedrock',
    title: 'Amazon Bedrock: one Converse API for many models (real boto3)',
    kind: 'Step',
    body: [
      '<strong>Amazon Bedrock</strong> hosts foundation models from Amazon and other providers behind one service. The <strong>Converse API</strong> gives them all the same shape: a system prompt, messages made of content blocks, inferenceConfig (maxTokens, temperature) and, in the reply, the message, stopReason and token <strong>usage</strong> (412 in, 9 out).',
      'The code uses the real boto3 client; only the network is replaced. boto3 sent a POST to bedrock-runtime.us-east-1.amazonaws.com and signed it with <strong>SigV4</strong> for the bedrock service. A message with a plain string instead of content blocks was rejected with ParamValidationError before anything was sent.',
      'The modelId <strong>us.amazon.nova-lite-v1:0</strong> is a cross-Region <strong>inference profile</strong>: the us. prefix lets Bedrock route to several US regions for more capacity, and eu. keeps traffic in Europe. Switching to another model means changing modelId only.',
    ],
    example: { title: 'A Bedrock call', steps: [
      'Enable access to the model in the console',
      'boto3.client(\'bedrock-runtime\', region)',
      'converse(modelId, messages, inferenceConfig)',
      'Log usage tokens for cost',
    ] },
    note: { title: 'In practice', text: 'Use converse_stream for chat UIs, Bedrock Guardrails for content filters, Knowledge Bases for managed RAG, and batch inference for large offline jobs. Request quota increases before launch.' },
    plain: [
      { term: 'Converse API', means: 'One request shape for all Bedrock models.', everyday: 'One plug that fits every socket.', ai: 'converse().' },
      { term: 'SigV4', means: 'AWS request signing with your credentials.', everyday: 'A signature on a cheque.', ai: 'AWS4-HMAC-SHA256.' },
      { term: 'inference profile', means: 'A model ID that routes across regions.', everyday: 'A taxi app sending the nearest free car.', ai: 'us. prefix.' },
    ],
    lines: part(2),
    facts: [
      { label: 'Usage', value: '412 in, 9 out' },
      { label: 'Endpoint', value: 'bedrock-runtime.us-east-1' },
      { label: 'Signing', value: 'SigV4' },
      { label: 'Bad message', value: 'caught before sending', hot: true },
    ],
    view: () => row(
      table({ title: 'Converse request and reply', cols: ['field'],
        rows: [['modelId'], ['system, messages[content blocks]'], ['inferenceConfig'], ['output.message, stopReason, usage']],
        lead: (i) => ['which model', 'what to say', 'how to generate', 'reply'][i], rowTone: (i) => (i === 3 ? 'keep' : '') }),
      col(codeBox(PY_BR, 'python', 'bedrock_converse.py'), output(OUT_BR, { title: 'Output', tone: (i) => (i === 2 ? 'keep' : i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'SageMaker',
    title: 'SageMaker AI: your own model behind a managed endpoint with variants and autoscaling',
    kind: 'Step',
    body: [
      'For <strong>your own model</strong>, SageMaker AI hosts a container image plus weights in S3, running as an <strong>execution role</strong>. You create a model, an <strong>endpoint config</strong> with production variants, and an <strong>endpoint</strong>. The code ran these real boto3 calls against moto, a local AWS stand-in.',
      'The config split traffic between two <strong>variants</strong>: current (risk-v1, weight 0.9) and canary (risk-v2, weight 0.1). Application Auto Scaling tracked <strong>70 invocations per instance</strong> between 2 and 8 instances, and invoke_endpoint returned a risk score from the current variant.',
      'To promote v2, you create a new endpoint config and call <strong>update_endpoint</strong>; SageMaker shifts traffic blue/green and callers keep the same endpoint name. Azure Machine Learning online endpoints and Vertex AI endpoints work the same way, with deployments and traffic splits.',
    ],
    example: { title: 'Deploy your own model', steps: [
      'Push image to ECR, weights to S3',
      'create_model with an execution role',
      'Endpoint config: variants and weights',
      'create_endpoint, then autoscaling',
    ] },
    note: { title: 'In practice', text: 'Use serverless or asynchronous inference for spiky or slow jobs, multi-model endpoints for many small models, and Shadow tests before a canary. Watch per-hour instance costs: an idle endpoint still bills.' },
    plain: [
      { term: 'endpoint config', means: 'Which models, instances and weights.', everyday: 'The rota for a shop.', ai: 'risk-cfg-1.' },
      { term: 'production variant', means: 'One model version behind an endpoint.', everyday: 'One of two checkout lanes.', ai: 'current, canary.' },
      { term: 'execution role', means: 'IAM role the endpoint runs as.', everyday: 'A staff badge with limited access.', ai: 'Reads S3 and ECR.' },
    ],
    lines: part(3),
    facts: [
      { label: 'Endpoint', value: 'InService' },
      { label: 'Weights', value: '0.9 current, 0.1 canary', hot: true },
      { label: 'Autoscaling', value: '70 per instance, 2 to 8' },
      { label: 'Promote', value: 'update_endpoint' },
    ],
    view: () => row(
      table({ title: 'endpoint risk', cols: ['model', 'instances', 'weight'],
        rows: [['risk-v1', '2', '0.9'], ['risk-v2', '1', '0.1']],
        lead: (i) => ['current', 'canary'][i], rowTone: (i) => (i === 1 ? 'hot' : '') }),
      col(codeBox(PY_SM, 'python', 'sagemaker_endpoint.py'), output(OUT_SM, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Azure OpenAI',
    title: 'Azure OpenAI in Microsoft Foundry: deployments, api-version and keyless Entra ID',
    kind: 'Step',
    body: [
      'On Azure you create a <strong>resource</strong>, then a <strong>deployment</strong> of a model with a name you choose. In API calls, the model parameter is <strong>your deployment name</strong> (support-bot), and it appears in the URL with an <strong>api-version</strong> query.',
      'The code used the real openai SDK’s AzureOpenAI client; only the network was replaced. With api_key it sent an <strong>api-key</strong> header. With azure_ad_token_provider it sent a <strong>Bearer</strong> token from Entra ID and no key; in production DefaultAzureCredential gets that token from a managed identity.',
      'The newer <strong>v1 API</strong> lets the plain OpenAI client work with base_url ending /openai/v1/, with no api-version. Each deployment has its own quota in <strong>tokens per minute</strong> and a type such as Standard, Data Zone or Global, which decides where requests are processed.',
    ],
    example: { title: 'Azure OpenAI setup', steps: [
      'Create resource in your region',
      'Deploy a model, name the deployment',
      'Give the app a managed identity + role',
      'Call with deployment name as model',
    ] },
    note: { title: 'In practice', text: 'Assign the Cognitive Services OpenAI User role to the app’s managed identity and turn off key access. Put Azure API Management in front for shared quotas, logging and load balancing across deployments.' },
    plain: [
      { term: 'deployment', means: 'A named copy of a model in your resource.', everyday: 'A table reserved under your name.', ai: 'support-bot.' },
      { term: 'api-version', means: 'Dated version of the Azure API.', everyday: 'An edition of a manual.', ai: '2024-10-21.' },
      { term: 'managed identity', means: 'An Azure identity for a workload.', everyday: 'A company badge, no password.', ai: 'Bearer token.' },
    ],
    lines: part(4),
    facts: [
      { label: 'model =', value: 'deployment name' },
      { label: 'Key auth', value: 'api-key header' },
      { label: 'Entra ID auth', value: 'Bearer, no key', hot: true },
      { label: 'v1 API', value: '/openai/v1/' },
    ],
    view: () => row(
      table({ title: 'three ways to call', cols: ['auth', 'URL'],
        rows: [['api-key', '/deployments/support-bot/...'], ['Bearer (Entra ID)', 'same'], ['api-key or Bearer', '/openai/v1/...']],
        lead: (i) => ['AzureOpenAI + key', 'AzureOpenAI + Entra', 'OpenAI, v1 API'][i], rowTone: (i) => (i === 1 ? 'keep' : '') }),
      col(codeBox(PY_AZ, 'python', 'azure_openai.py'), output(OUT_AZ, { title: 'Output', tone: (i) => (i === 1 ? 'hot' : i === 3 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Vertex AI',
    title: 'Gemini on Vertex AI: project, region and short-lived tokens (real google-genai SDK)',
    kind: 'Step',
    body: [
      'On Google Cloud, <strong>Vertex AI</strong> serves Gemini and partner models (through Model Garden) and hosts your own models. The <strong>google-genai</strong> SDK with vertexai=True, a <strong>project</strong> and a <strong>location</strong> sends requests to a regional URL with both in the path.',
      'The call went to europe-west4-aiplatform.googleapis.com/.../projects/acme-ml/locations/europe-west4/publishers/google/models/gemini-2.5-flash:generateContent with a <strong>Bearer</strong> OAuth token. In production, <strong>Application Default Credentials</strong> fetch short-lived tokens for the workload’s service account.',
      'The same SDK with an API key talks to the <strong>Gemini Developer API</strong> at generativelanguage.googleapis.com with an x-goog-api-key header. It is quicker to start with, but Vertex adds IAM, region choice, private networking and enterprise data terms.',
    ],
    example: { title: 'Vertex setup', steps: [
      'Enable the Vertex AI API in a project',
      'Give the service account Vertex AI User',
      'genai.Client(vertexai=True, project, location)',
      'generate_content(model, contents, config)',
    ] },
    note: { title: 'In practice', text: 'Pick a region close to users and data, or location=\'global\' when residency does not matter and you want more capacity. Use Provisioned Throughput for steady high traffic and batch prediction for offline work.' },
    plain: [
      { term: 'project', means: 'Google Cloud’s container for resources and billing.', everyday: 'A folder with its own budget.', ai: 'acme-ml.' },
      { term: 'ADC', means: 'Application Default Credentials.', everyday: 'Finding the badge you are wearing.', ai: 'Short-lived token.' },
      { term: 'Model Garden', means: 'Vertex catalogue of models.', everyday: 'A menu of dishes.', ai: 'Gemini and partners.' },
    ],
    lines: part(5),
    facts: [
      { label: 'Host', value: 'europe-west4-aiplatform' },
      { label: 'Path has', value: 'project and region', hot: true },
      { label: 'Auth', value: 'Bearer OAuth token' },
      { label: 'Developer API', value: 'API key header' },
    ],
    view: () => row(
      table({ title: 'same SDK, two backends', cols: ['host', 'auth'],
        rows: [['REGION-aiplatform.googleapis.com', 'OAuth token (IAM)'], ['generativelanguage.googleapis.com', 'API key']],
        lead: (i) => ['Vertex AI', 'Developer API'][i], rowTone: (i) => (i === 0 ? 'keep' : '') }),
      col(codeBox(PY_VX, 'python', 'vertex_gemini.py'), output(OUT_VX, { title: 'Output', tone: (i) => (i === 1 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Identity',
    title: 'Identity without keys: workload identity on each cloud and least-privilege access',
    kind: 'Step',
    body: [
      'Long-lived keys in code or CI leak. Each cloud lets a workload prove who it is instead: an <strong>IAM role</strong> on AWS, a <strong>managed identity</strong> on Azure, a <strong>service account</strong> on Google Cloud, and <strong>workload identity federation</strong> for CI and other clouds.',
      'GitHub Actions sent its <strong>OIDC token</strong> to AWS STS (moto) and got temporary keys starting ASIA, valid for 15 minutes; the role’s trust policy allows only the main branch of one repository. Nothing was stored in GitHub secrets.',
      'Grant <strong>least privilege</strong>. The policy allows InvokeModel only on the Nova Lite model and its profile, so a different model and a model customisation job were both denied by the small evaluator.',
    ],
    example: { title: 'Keyless setup', steps: [
      'Create the role or identity',
      'Trust only your workload or repo',
      'Grant only the actions and models used',
      'No keys in code, env files or CI',
    ] },
    note: { title: 'In practice', text: 'Use IAM Access Analyzer, Azure role assignments review and Google’s IAM recommender to remove unused permissions. Separate roles for training, serving and CI.' },
    plain: [
      { term: 'workload identity', means: 'An identity for code, not a person.', everyday: 'A delivery van’s permit.', ai: 'Role, managed identity.' },
      { term: 'OIDC federation', means: 'Swap a signed token for cloud keys.', everyday: 'Showing a passport to get a day pass.', ai: 'GitHub -> STS.' },
      { term: 'least privilege', means: 'Only the access needed.', everyday: 'A key to one room, not the building.', ai: 'One model ARN.' },
    ],
    lines: part(6),
    facts: [
      { label: 'CI keys', value: 'ASIA, 15 minutes', hot: true },
      { label: 'Stored secrets', value: 'none' },
      { label: 'Allowed model', value: 'Nova Lite only' },
      { label: 'Other actions', value: 'denied' },
    ],
    view: () => row(
      table({ title: 'least-privilege check', cols: ['result'],
        rows: [['ALLOW'], ['DENY'], ['DENY']],
        lead: (i) => ['InvokeModel, Nova Lite', 'InvokeModel, Nova Premier', 'CreateModelCustomizationJob'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_ID, 'python', 'workload_identity.py'), output(OUT_ID, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 2 || i === 3 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Quotas',
    title: 'Quotas, throttling and retries: what the real SDKs do on a 429',
    kind: 'Step',
    body: [
      'Every model API has <strong>quotas</strong>: tokens and requests per minute per model, deployment or account. Over the limit you get <strong>HTTP 429</strong> (ThrottlingException on Bedrock). An example 100,000 tokens per minute at 1,500 tokens per request allows only 66 requests per minute.',
      'The openai SDK got two 429s, waited as the <strong>retry-after-ms</strong> header said, and succeeded on attempt 3 in 0.8 s. With max_retries=0 the <strong>RateLimitError</strong> went straight to the caller. boto3 in <strong>adaptive</strong> mode retried Bedrock throttling with growing waits of 1.0 and 2.3 s and succeeded on attempt 3.',
      'Retries smooth short bursts but do not add capacity. For more, ask for a quota increase, add deployments or regions, use cross-Region profiles or reserved throughput, and queue work that can wait.',
    ],
    example: { title: 'Living with quotas', steps: [
      'Know your TPM and RPM per model',
      'Retry 429 with backoff and jitter',
      'Respect Retry-After, cap attempts',
      'Add capacity before launch',
    ] },
    note: { title: 'In practice', text: 'Count tokens before sending, set max_tokens, and alert on 429 rates. Put a gateway (API Management, a LiteLLM proxy or your own) in front to spread load over deployments and regions.' },
    plain: [
      { term: 'TPM', means: 'Tokens per minute allowed.', everyday: 'Litres per minute from a tap.', ai: '100,000.' },
      { term: 'backoff', means: 'Wait longer after each failure.', everyday: 'Calling back later and later.', ai: '1.0 s, 2.3 s.' },
      { term: 'Retry-After', means: 'Header saying when to try again.', everyday: 'Back in 5 minutes sign.', ai: 'retry-after-ms.' },
    ],
    lines: part(7),
    facts: [
      { label: 'openai SDK', value: 'success on attempt 3', hot: true },
      { label: 'max_retries=0', value: 'RateLimitError' },
      { label: 'boto3 adaptive', value: '3 attempts' },
      { label: 'Example quota', value: '66 requests/min' },
    ],
    view: () => row(
      table({ title: 'two 429s, then success', cols: ['attempts', 'result'],
        rows: [['3', 'answer in 0.8 s'], ['1', 'RateLimitError'], ['3', 'answer after backoff']],
        lead: (i) => ['openai, max_retries=3', 'openai, max_retries=0', 'boto3 adaptive'][i], rowTone: (i) => (i === 1 ? 'drop' : '') }),
      col(codeBox(PY_QUOTA, 'python', 'quotas_retries.py'), output(OUT_QUOTA, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Residency',
    title: 'Data residency and private networking: check each deployment against the rules',
    kind: 'Step',
    body: [
      'Many companies must keep customer data in a region, such as the EU. Check four things for every deployment: the <strong>region</strong>, whether routing is <strong>global</strong> (requests may be processed elsewhere), whether it is reachable only over a <strong>private endpoint</strong>, and whether stored data uses a <strong>customer-managed key</strong>.',
      'The checker passed the Bedrock deployment (eu-central-1, eu. profile, VPC endpoint). It flagged the Azure one for <strong>Global Standard</strong> routing and public access, and the Vertex one for no customer-managed key and prompt logs kept <strong>400 days</strong>, beyond a 90-day policy. The configs are examples.',
      'Private access is <strong>PrivateLink</strong> on AWS, <strong>Private Endpoint</strong> on Azure and <strong>Private Service Connect</strong> on Google Cloud. All three say they do not use API prompts to train their models by default, but read each model’s terms, region list and abuse-monitoring retention.',
    ],
    example: { title: 'Residency review', steps: [
      'Region and routing type',
      'Private endpoint, public access off',
      'Customer-managed keys',
      'Log retention within policy',
    ] },
    note: { title: 'In practice', text: 'Write these rules as policy-as-code (AWS Config, Azure Policy, Google Organization Policy) so a non-compliant deployment is blocked or flagged automatically, not found in an audit.' },
    plain: [
      { term: 'data residency', means: 'Where data is stored and processed.', everyday: 'Keeping documents in one country.', ai: 'EU only.' },
      { term: 'private endpoint', means: 'Reach a service inside your network.', everyday: 'A private corridor instead of the street.', ai: 'PrivateLink.' },
      { term: 'customer-managed key', means: 'Encryption key you control.', everyday: 'Your own lock on a rented locker.', ai: 'KMS, Key Vault.' },
    ],
    lines: part(8),
    facts: [
      { label: 'Bedrock (eu.)', value: 'OK', hot: true },
      { label: 'Azure', value: 'global routing, public' },
      { label: 'Vertex', value: 'no CMK, 400-day logs' },
      { label: 'Log policy', value: '90 days' },
    ],
    view: () => row(
      table({ title: 'EU support bot deployments', cols: ['result'],
        rows: [['OK'], ['2 findings'], ['2 findings']],
        lead: (i) => ['Bedrock, eu-central-1', 'Azure, swedencentral', 'Vertex, europe-west4'][i], rowTone: (i) => (i === 0 ? 'keep' : 'drop') }),
      col(codeBox(PY_PRIV, 'python', 'residency_check.py'), output(OUT_PRIV, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 1 || i === 2 ? 'drop' : '') })),
    ),
  },
  {
    label: 'Cost',
    title: 'Cost: on-demand tokens, batch, reserved throughput or your own model',
    kind: 'Step',
    body: [
      'Price one answer first. With 400 input and 150 output tokens at example prices of 0.06 and 0.24 per million, an answer costs <strong>0.00006</strong>. At 10,000 answers a day that is 18 a month on demand, and 9 with <strong>batch</strong>, which is often about half price for work that can wait.',
      '<strong>Reserved throughput</strong> (Provisioned Throughput on Bedrock and Vertex, PTUs on Azure) is a fixed hourly price, 30,240 a month in this example, worth it only for steady heavy traffic or guaranteed capacity. <strong>Self-hosting</strong> a small model on 3 GPUs cost 5,400 a month.',
      'Self-hosting paid off only above about <strong>3 million answers a day</strong>, and only if the small model is good enough and you can run it. Cheaper first steps: shorter prompts, prompt caching, a smaller model for easy questions, and batch for offline jobs.',
    ],
    example: { title: 'Cost decision', steps: [
      'Tokens per answer x price',
      'x answers per day x 30',
      'Compare batch, reserved, self-hosted',
      'Cut tokens before changing setup',
    ] },
    note: { title: 'In practice', text: 'Tag every request with team and feature, export usage to a dashboard, and set budgets and alerts in each cloud. Recheck prices often: model prices fall quickly.' },
    plain: [
      { term: 'on-demand', means: 'Pay per token used.', everyday: 'Paying per taxi ride.', ai: '0.00006 per answer.' },
      { term: 'reserved throughput', means: 'Fixed capacity per hour.', everyday: 'Leasing a car.', ai: '30,240 a month.' },
      { term: 'break-even', means: 'Volume where two options cost the same.', everyday: 'When a monthly pass beats single tickets.', ai: '3 million a day.' },
    ],
    lines: part(9),
    facts: [
      { label: 'Per answer', value: '0.00006' },
      { label: '10,000 a day', value: '18 a month' },
      { label: 'Self-hosted', value: '5,400 a month' },
      { label: 'Break-even', value: '3 million a day', hot: true },
    ],
    view: () => row(
      table({ title: 'per month, example prices', cols: ['on-demand', 'batch', 'self-hosted'],
        rows: [['18', '9', '5,400'], ['1,800', '900', '5,400'], ['36,000', '18,000', '5,400']],
        lead: (i) => ['10,000/day', '1 million/day', '20 million/day'][i], rowTone: (i) => (i === 2 ? 'hot' : '') }),
      col(codeBox(PY_COST, 'python', 'cost_options.py'), output(OUT_COST, { title: 'Output', tone: (i) => (i === 0 ? 'keep' : i === 3 ? 'hot' : '') })),
    ),
  },
  {
    label: 'Portability',
    title: 'One thin interface over three providers, with failover',
    kind: 'Step',
    body: [
      'Most teams run on one main cloud, but a <strong>thin interface</strong> over model providers helps you switch models, compare them and <strong>fail over</strong> during an outage or quota problem. Each provider needs only a small adapter function.',
      'The same question went through the real Bedrock, Azure OpenAI and Vertex AI clients from parts 2, 4 and 5 and came back with 421, 407 and 413 tokens. When the primary Bedrock client got <strong>ServiceUnavailableException</strong> after its retries, the call failed over to Azure OpenAI.',
      'Keep the layer thin: one request and response shape, prompts tested on each model, and <strong>evals</strong> before moving traffic (15 Model Evaluation). Do not hide real differences such as quotas, residency and features like tool calling.',
    ],
    example: { title: 'Portable design', steps: [
      'One ask(question) interface',
      'An adapter per provider',
      'Failover on 429 and 5xx',
      'Evals before switching traffic',
    ] },
    note: { title: 'Interview tip', text: 'Cover the service map, Bedrock and the Converse API, SageMaker endpoints with variants and autoscaling, Azure OpenAI deployments and Entra ID, Vertex AI with project and region, keyless workload identity and least privilege, quotas and 429 retries, residency and private endpoints, cost options and break-even, and a thin failover layer.' },
    plain: [
      { term: 'adapter', means: 'Code that translates to one provider.', everyday: 'A travel plug adapter.', ai: 'ask_azure().' },
      { term: 'failover', means: 'Switch to a backup when the main fails.', everyday: 'A spare tyre.', ai: 'Bedrock -> Azure.' },
      { term: 'gateway', means: 'A proxy in front of model APIs.', everyday: 'A switchboard.', ai: 'LiteLLM, API Management.' },
    ],
    lines: part(10),
    facts: [
      { label: 'Providers called', value: '3, same answer' },
      { label: 'Tokens', value: '421 / 407 / 413' },
      { label: 'Primary failed', value: 'ServiceUnavailable' },
      { label: 'Served by', value: 'Azure OpenAI', hot: true },
    ],
    view: () => row(
      col(
        table({ title: 'one question, three providers', cols: ['tokens'],
          rows: [['421'], ['407'], ['413']],
          lead: (i) => ['Bedrock', 'Azure OpenAI', 'Vertex AI'][i], rowTone: () => '' }),
        callout('Start where your data lives, call models with workload identity and least privilege, plan quotas and retries, keep data in the right region on private endpoints, price per answer before choosing a setup, and keep a thin layer so you can fail over.', 'hot'),
      ),
      col(codeBox(PY_MULTI, 'python', 'multi_provider.py'), output(OUT_MULTI, { title: 'Output', tone: (i) => (i === 3 ? 'drop' : i === 4 ? 'keep' : '') })),
    ),
  },
  {
    label: 'Interview',
    title: 'Ten questions interviewers ask about AWS / Azure / GCP',
    kind: 'Interview',
    body: [
      'Cover the answers, say each one out loud in under a minute, then check. Each answer points back to the step or exercise that shows it.',
      'Questions 2, 4, 6 and 7 come up most: Bedrock and the Converse API, Azure OpenAI deployments, keyless identity, and handling 429s. Expect a follow-up asking how you would run an AI feature on the cloud the company already uses, securely and in the right region.',
    ],
    example: { title: 'A one-minute answer, in four moves', steps: [
      'Say what it is in one plain sentence.',
      'Give an example from a real run.',
      'Say when it matters or when you would use it.',
      'Name the trade-off or the common mistake.',
    ] },
    note: { title: 'Watch out', text: 'For an applied role, describe an AI feature you shipped or would ship on one cloud: which model service and why, how the app authenticates without keys, the quota you planned for and how you retry, where the data stays and how it is reached privately, what it costs per answer, and how you could switch provider.' },
    view: () => row(col(...CSP_QA.slice(0, 5)), col(...CSP_QA.slice(5))),
  },
  {
    label: 'Practice',
    title: 'Five exercises, with checked answers',
    kind: 'Practice',
    body: [
      'Do each exercise on paper before you look at the output. The answers were printed by running the solutions (part 11 of the code panel), which import only math.',
      'Exercise 1 is token cost; 2 is quotas; 3 is backoff; 4 is canary traffic; 5 is break-even.',
    ],
    example: { title: 'How to practise each one', steps: [
      'Predict the output before you run your code.',
      'Write the code without looking at the solution.',
      'Compare with the P1 to P5 lines.',
      'Change one number or row and predict the new result before you rerun.',
    ] },
    note: { title: 'Stretch', text: 'Open a free-tier account on the cloud you are most likely to use at work, call its model API from a small FastAPI app with a role or managed identity instead of a key, add retries for 429, log tokens per request, and write down the cost per answer.' },
    lines: part(11),
    view: () => row(
      col(...CSP_PRACTICE_CARDS),
      col(
        codeBox(CSP_PY_PRACTICE, 'python', 'practice.py'),
        output(CSP_OUT_PRACTICE, { title: 'Answers', tone: () => '' }),
      ),
    ),
  },
  ],
};
