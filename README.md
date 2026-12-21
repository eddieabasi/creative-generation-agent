# Creative Generation and Optimization Agent

Agent that generates, iterates, and ranks advertising creatives: headlines, body copy, CTAs, and image prompts. A brief supplies the campaign objective, audience, inventory type, and constraints. The service retrieves brand guidelines and past performance, runs DSPy generate, critique, and optimize modules, and returns structured results with explanations.

The local MVP runs without Vertex AI or Secret Manager. Production uses Cloud Run, Secret Manager, and Vertex AI Gemini plus Vertex embeddings. Paid GCP resources are not required to develop or test.

## Architecture

```
Caller
  |
  +-- POST /generate
  +-- POST /optimize
  +-- POST /iterate
  +-- GET  /health
  |
  v
Creative agent
  1. retrieve brand and performance chunks (RAG)
  2. budget the retrieved evidence into DSPy inputs
  3. generate one or more creative variants
  4. critique and score the variants
  5. apply character and claim guardrails
  6. rank options and explain the recommendation
```

Design choices:

- Prompt layer: DSPy modules in `app/prompts/modules.py` for generate, critique, and optimize. Each module receives budgeted `brand_evidence` plus the brief. A custom DSPy engine forwards the formatted prompt to `GeminiClient.complete_json`.
- Model gateway: mock Gemini by default; Vertex AI Gemini when `GEMINI_PROVIDER=vertex`; LiteLLM when `GEMINI_PROVIDER=litellm`. The mock reads retrieved evidence from the DSPy prompt, so changing or removing chunks changes creative text, critic notes, and optimized copy.
- RAG store: in-memory library loaded from `data/brand_library.json`. Local hashing embeddings keep tests offline. Vertex `text-embedding-005` is used when `EMBEDDING_PROVIDER=vertex`. Cloud SQL or pgvector can replace `MemoryBrandStore` later; the retriever contract stays the same.
- Context window: retrieval returns the top-k brand chunks, then `summarize_chunks` drops or truncates lower-scoring text to `CONTEXT_CHAR_BUDGET`. That budgeted text is the DSPy `brand_evidence` field.

Gemini calls go through `GeminiClient.complete_json`, so tests inject `MockGeminiClient`. `/health` reports `prompt_layer` as `dspy`.

## Local setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
uv run uvicorn app.main:app --host 0.0.0.0 --port 8080
```

```bash
curl -s http://127.0.0.1:8080/health
```

Run the sample brief in process:

```bash
uv run python scripts/seed_brand_data.py
```

## Example generation request

Sample brand: Northstar Outdoor. Sample brief lives in `tests/fixtures/brief.json`.

```bash
curl -s http://127.0.0.1:8080/generate \
  -H 'Content-Type: application/json' \
  -d @tests/fixtures/brief.json
```

Example input:

```json
{
  "brand_id": "northstar-outdoor",
  "campaign_objective": "Drive spring trail-running shoe sales among urban runners",
  "target_audience": "City runners 25-40 who train before work",
  "inventory_type": "paid_social",
  "performance_constraints": {
    "max_headline_chars": 40,
    "max_body_chars": 125,
    "forbidden_claims": ["cure injury", "guaranteed PR"],
    "objective_metric": "ctr"
  },
  "variant_count": 3,
  "score_variants": true
}
```

Example output shape:

```json
{
  "request_id": "…",
  "brand_id": "northstar-outdoor",
  "recommended_variant_id": "v1",
  "explanation": "Recommended v1 (product-proof, score 88). …",
  "model": "mock-gemini",
  "variants": [
    {
      "rank": 1,
      "creative": {
        "variant_id": "v1",
        "headline": "Wet rock, steady foot.",
        "body": "Trail outsole bite for dawn loops on wet granite. …",
        "cta": "Shop trail shoes",
        "image_prompt": "Close crop of a trail shoe on wet granite at dawn…",
        "angle": "product-proof",
        "rationale": "Matches the past paid social winner that named traction and weather."
      },
      "score": {
        "overall": 88,
        "brand_fit": 91,
        "clarity": 89,
        "cta_strength": 86,
        "constraint_compliance": 92,
        "notes": "Specific product proof and brand-safe language."
      }
    }
  ],
  "context_used": [
    {
      "doc_id": "ns-past-social-win",
      "kind": "past_performance",
      "title": "Paid social winner, spring shoes",
      "score": 0.42,
      "excerpt": "…"
    }
  ]
}
```

Refine a creative:

```bash
curl -s http://127.0.0.1:8080/optimize \
  -H 'Content-Type: application/json' \
  -d @tests/fixtures/optimize.json
```

`POST /iterate` is the same handler as `POST /optimize`.

If `CREATIVE_API_TOKEN` is set, send `Authorization: Bearer <token>` or `X-Api-Token: <token>`. `/health` stays open.

## Tests

```bash
uv run pytest
```

Coverage includes DSPy signatures, RAG retrieval, mocked generation, optimization, API routes, a storyboard that generates from the sample brief, and grounding tests that fail if creative text stays the same after retrieved chunks change or disappear.

## Configuration

| Variable | Local default | Purpose |
| --- | --- | --- |
| `APP_ENV` | `local` | `local`, `test`, or `production` |
| `GEMINI_PROVIDER` | `mock` | `mock`, `vertex`, or `litellm` |
| `EMBEDDING_PROVIDER` | `local` | `local` hashing embeddings or `vertex` |
| `RAG_STORE` | `memory` | In-memory brand library |
| `RAG_TOP_K` | `6` | Retrieved chunks per request |
| `CONTEXT_CHAR_BUDGET` | `6000` | Character budget for retrieved evidence |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Vertex or LiteLLM model id |
| `EMBEDDING_MODEL` | `text-embedding-005` | Vertex embedding model |
| `GOOGLE_CLOUD_PROJECT` | empty | Required for Vertex |
| `GOOGLE_CLOUD_LOCATION` | `us-central1` | Vertex region |
| `CREATIVE_API_TOKEN` | empty | Optional locally; required in production |
| `BRAND_LIBRARY_PATH` | `data/brand_library.json` | Seed brand library |

Local runs load `.env`. Production should inject secrets from Secret Manager rather than baking them into the image.

## GCP deployment

These commands create billable resources. Do not run them unless you intend to deploy.

IAM for the runtime service account:

- `roles/aiplatform.user` for Gemini and embeddings
- `roles/secretmanager.secretAccessor` for the API token
- Artifact Registry reader if Cloud Run pulls from Artifact Registry

```bash
export PROJECT_ID=your-project
export REGION=us-central1
export SERVICE=creative-generation-agent

gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  aiplatform.googleapis.com secretmanager.googleapis.com cloudbuild.googleapis.com

gcloud iam service-accounts create creative-generation \
  --display-name="Creative generation runtime"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:creative-generation@${PROJECT_ID}.iam.gserviceaccount.com" \
  --role="roles/aiplatform.user"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:creative-generation@${PROJECT_ID}.iam.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor"

printf '%s' "$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  | gcloud secrets create creative-api-token --data-file=-

gcloud artifacts repositories create creative-generation \
  --repository-format=docker --location="$REGION"

gcloud builds submit --config cloudbuild.yaml
```

Cloud Build trigger, optional:

```bash
gcloud builds triggers create github \
  --repo-name=creative-generation-agent \
  --repo-owner=eddieabasi \
  --branch-pattern='^main$' \
  --build-config=cloudbuild.yaml
```

The repository also includes `.github/workflows/test.yml` to run `uv run pytest` on pull requests.

Manual Cloud Run deploy after a local image build:

```bash
gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --service-account="creative-generation@${PROJECT_ID}.iam.gserviceaccount.com" \
  --no-allow-unauthenticated \
  --set-env-vars="APP_ENV=production,GEMINI_PROVIDER=vertex,EMBEDDING_PROVIDER=vertex,GOOGLE_CLOUD_PROJECT=${PROJECT_ID}" \
  --set-secrets="CREATIVE_API_TOKEN=creative-api-token:latest"
```

## Security notes

- No secrets are hardcoded. Tokens and project ids come from the environment or Secret Manager.
- Production refuses to start without `CREATIVE_API_TOKEN`. Vertex mode also requires `GOOGLE_CLOUD_PROJECT`.
- The container runs as a non-root user.
- Cloud Run is configured with `--no-allow-unauthenticated`.
- Logs record retrieved document ids and the preferred variant. They do not record API tokens.

## Contribution workflow

1. Branch from `main`.
2. Keep commits conventional: `feat:`, `test:`, `chore:`, `docs:`.
3. Run `uv run pytest`.
4. Open a pull request. Do not merge until review.

`main` is the protected branch. GitHub Actions runs the test workflow on pull requests.
