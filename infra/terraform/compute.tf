# ---------- AWS Glue: el mismo ETL Medallion de Spark ----------
resource "aws_s3_object" "glue_script" {
  bucket = aws_s3_bucket.ml.id
  key    = "scripts/spark_etl.py"
  source = "${path.module}/../../src/features/spark_etl.py"
  etag   = filemd5("${path.module}/../../src/features/spark_etl.py")
}

resource "aws_s3_object" "glue_reglas" {
  bucket = aws_s3_bucket.ml.id
  key    = "scripts/reglas.py"
  source = "${path.module}/../../src/features/reglas.py"
  etag   = filemd5("${path.module}/../../src/features/reglas.py")
}

resource "aws_glue_job" "features" {
  name              = "${local.nombre}-etl-medallion"
  role_arn          = aws_iam_role.glue.arn
  glue_version      = "4.0"
  worker_type       = "G.1X"
  number_of_workers = var.glue_workers
  timeout           = 30

  command {
    name            = "glueetl"
    script_location = "s3://${aws_s3_bucket.ml.id}/${aws_s3_object.glue_script.key}"
    python_version  = "3"
  }

  default_arguments = {
    "--input"                            = "s3://${aws_s3_bucket.ml.id}/landing/cs-training.csv"
    "--output"                           = "s3://${aws_s3_bucket.ml.id}/lake"
    "--extra-py-files"                   = "s3://${aws_s3_bucket.ml.id}/${aws_s3_object.glue_reglas.key}"
    "--enable-metrics"                   = "true"
    "--enable-continuous-cloudwatch-log" = "true"
    "--job-language"                     = "python"
  }
}

# ---------- Reentrenamiento programado: EventBridge -> SageMaker Pipeline ----------
resource "aws_cloudwatch_event_rule" "reentrenamiento" {
  count               = var.habilitar_reentrenamiento ? 1 : 0
  name                = "${local.nombre}-reentrenamiento"
  schedule_expression = var.reentrenamiento_cron
}

resource "aws_cloudwatch_event_target" "pipeline" {
  count    = var.habilitar_reentrenamiento ? 1 : 0
  rule     = aws_cloudwatch_event_rule.reentrenamiento[0].name
  arn      = "arn:aws:sagemaker:${var.region}:${data.aws_caller_identity.actual.account_id}:pipeline/riesgo-crediticio-pipeline"
  role_arn = aws_iam_role.events[0].arn

  sagemaker_pipeline_target {
    pipeline_parameter_list {
      name  = "InputData"
      value = "s3://${aws_s3_bucket.ml.id}/landing/cs-training.csv"
    }
  }
}

# ---------- EKS opcional (apagado por defecto por costo) ----------
data "aws_availability_zones" "disponibles" {
  count = var.habilitar_eks ? 1 : 0
  state = "available"
}

module "vpc" {
  count   = var.habilitar_eks ? 1 : 0
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.8"

  name               = "${local.nombre}-vpc"
  cidr               = "10.20.0.0/16"
  azs                = slice(data.aws_availability_zones.disponibles[0].names, 0, 2)
  private_subnets    = ["10.20.1.0/24", "10.20.2.0/24"]
  public_subnets     = ["10.20.101.0/24", "10.20.102.0/24"]
  enable_nat_gateway = true
  single_nat_gateway = true

  private_subnet_tags = { "kubernetes.io/role/internal-elb" = 1 }
  public_subnet_tags  = { "kubernetes.io/role/elb" = 1 }
}

module "eks" {
  count   = var.habilitar_eks ? 1 : 0
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.24"

  cluster_name                             = "${local.nombre}-eks"
  cluster_version                          = var.eks_version
  vpc_id                                   = module.vpc[0].vpc_id
  subnet_ids                               = module.vpc[0].private_subnets
  cluster_endpoint_public_access           = true
  enable_cluster_creator_admin_permissions = true
  enable_irsa                              = true

  eks_managed_node_groups = {
    general = {
      instance_types = ["t3.medium"]
      min_size       = 1
      max_size       = 3
      desired_size   = 2
    }
  }
}
