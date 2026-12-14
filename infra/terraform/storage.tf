# ---------- S3: datos crudos, features, modelos y scripts ----------
resource "aws_s3_bucket" "ml" {
  bucket        = local.bucket_name
  force_destroy = var.entorno != "prod"
}

resource "aws_s3_bucket_versioning" "ml" {
  bucket = aws_s3_bucket.ml.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "ml" {
  bucket = aws_s3_bucket.ml.id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
  }
}

resource "aws_s3_bucket_public_access_block" "ml" {
  bucket                  = aws_s3_bucket.ml.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "ml" {
  bucket = aws_s3_bucket.ml.id
  rule {
    id     = "limpiar-artefactos-temporales"
    status = "Enabled"
    filter { prefix = "tmp/" }
    expiration { days = 7 }
  }
  rule {
    id     = "versiones-antiguas"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration { noncurrent_days = 30 }
  }
}

# ---------- ECR: imagen de inferencia ----------
resource "aws_ecr_repository" "inferencia" {
  name                 = "${var.proyecto}-inferencia"
  image_tag_mutability = "IMMUTABLE"
  force_delete         = var.entorno != "prod"
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_lifecycle_policy" "inferencia" {
  repository = aws_ecr_repository.inferencia.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Conservar solo las 10 imagenes mas recientes"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 10 }
      action       = { type = "expire" }
    }]
  })
}

# ---------- Model Registry ----------
resource "aws_sagemaker_model_package_group" "riesgo" {
  model_package_group_name        = var.proyecto
  model_package_group_description = "Modelos de probabilidad de mora grave a 2 anios (Give Me Some Credit)"
}

# ---------- Logs y monitoreo ----------
resource "aws_cloudwatch_log_group" "inferencia" {
  name              = "/ml/${local.nombre}/inferencia"
  retention_in_days = 30
}

resource "aws_sns_topic" "alertas" {
  name = "${local.nombre}-alertas"
}

# Alarma cuando el PSI publicado por src/monitoring/drift.py supera 0.25
resource "aws_cloudwatch_metric_alarm" "drift" {
  alarm_name          = "${local.nombre}-drift-psi"
  namespace           = "RiesgoCrediticio/Monitoreo"
  metric_name         = "PSIMax"
  dimensions          = { Endpoint = var.proyecto }
  statistic           = "Maximum"
  period              = 86400
  evaluation_periods  = 1
  threshold           = 0.25
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_description   = "Drift en las features del modelo: evaluar reentrenamiento"
  alarm_actions       = [aws_sns_topic.alertas.arn]
}
