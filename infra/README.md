# AWS reference deployment (not deployed)

`terraform/` describes how the same container would run on AWS. It is checked by CI
(`terraform fmt`, `init -backend=false`, `validate`) but has never been applied, because the
project's rule is zero cost: the live demo runs on a free Hugging Face Space.

| AWS service | Role |
|---|---|
| App Runner | Runs the Docker image (FastAPI + chat UI) with autoscaling and HTTPS |
| ECR | Image registry |
| RDS PostgreSQL 16 + pgvector | Plan-document vectors (`DATABASE_URL`), HNSW cosine index |
| S3 (versioned, private) | Monthly price Parquet and plan PDFs from the data refresh |
| Secrets Manager | Database URL and the LLM API key |
| VPC, NAT | Private database; outbound access for the LLM API |

To apply it you would build and push the image to the ECR repository, then
`terraform apply -var image_tag=<tag> -var llm_api_key=...`. This creates billable resources
(RDS, NAT gateway, App Runner).
