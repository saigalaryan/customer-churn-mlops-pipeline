output "data_bucket" {
  description = "Raw data bucket name."
  value       = aws_s3_bucket.data.bucket
}

output "artifacts_bucket" {
  description = "MLflow artifacts bucket name."
  value       = aws_s3_bucket.artifacts.bucket
}

output "ecr_repository_url" {
  description = "ECR repository URL for the API image."
  value       = aws_ecr_repository.api.repository_url
}

output "sagemaker_role_arn" {
  description = "IAM role ARN used by SageMaker."
  value       = aws_iam_role.sagemaker.arn
}

output "sagemaker_endpoint_name" {
  description = "Production SageMaker endpoint name."
  value       = aws_sagemaker_endpoint.api.name
}
