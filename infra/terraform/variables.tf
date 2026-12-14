variable "region" {
  type    = string
  default = "us-east-1"
}

variable "proyecto" {
  type    = string
  default = "riesgo-crediticio"
}

variable "entorno" {
  type    = string
  default = "dev"
}

variable "glue_workers" {
  description = "Número de workers G.1X del job de Glue (mínimo 2)"
  type        = number
  default     = 2
}

variable "reentrenamiento_cron" {
  description = "Programación del reentrenamiento (EventBridge). Por defecto: lunes 05:00 UTC"
  type        = string
  default     = "cron(0 5 ? * MON *)"
}

variable "habilitar_reentrenamiento" {
  description = "Crea la regla de EventBridge que ejecuta el SageMaker Pipeline periódicamente"
  type        = bool
  default     = false
}

variable "habilitar_eks" {
  description = "Crea VPC + clúster EKS para servir la API. OJO: EKS cobra ~0.10 USD/hora por el control plane"
  type        = bool
  default     = false
}

variable "eks_version" {
  type    = string
  default = "1.30"
}
