variable "aws_region" {
  description = "AWS region for all resources."
  type        = string
  default     = "ap-south-1"
}

variable "environment" {
  description = "Deployment environment."
  type        = string
  default     = "prod"
}

variable "project" {
  description = "Project tag value."
  type        = string
  default     = "mlops-churn"
}

variable "sagemaker_endpoint_name" {
  description = "SageMaker endpoint name."
  type        = string
  default     = "churn-predictor-prod"
}
