terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.60"
    }
  }
  # Recomendado: estado remoto en S3 con bloqueo
  # backend "s3" {
  #   bucket       = "mi-terraform-state"
  #   key          = "riesgo-crediticio/terraform.tfstate"
  #   region       = "us-east-1"
  #   use_lockfile = true
  # }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      Proyecto  = var.proyecto
      Entorno   = var.entorno
      ManagedBy = "terraform"
    }
  }
}

data "aws_caller_identity" "actual" {}

locals {
  nombre      = "${var.proyecto}-${var.entorno}"
  bucket_name = "${local.nombre}-${data.aws_caller_identity.actual.account_id}"
}
