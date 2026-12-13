variable "region" {
  type    = string
  default = "us-east-2"
}

variable "name" {
  type    = string
  default = "hospital-price-finder"
}

variable "image_tag" {
  description = "Tag of the image pushed to the ECR repository created here"
  type        = string
  default     = "latest"
}

variable "llm_api_key" {
  description = "Groq or Gemini API key, stored in Secrets Manager"
  type        = string
  sensitive   = true
  default     = ""
}

variable "llm_provider_env" {
  description = "Environment variable the app reads the key from (GROQ_API_KEY or GOOGLE_API_KEY)"
  type        = string
  default     = "GROQ_API_KEY"
}

variable "db_instance_class" {
  type    = string
  default = "db.t4g.micro"
}

variable "app_cpu" {
  type    = string
  default = "1 vCPU"
}

variable "app_memory" {
  type    = string
  default = "3 GB"
}
