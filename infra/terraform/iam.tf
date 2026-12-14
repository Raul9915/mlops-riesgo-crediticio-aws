# ---------- Rol de ejecución de SageMaker (pipelines, training, processing, endpoints) ----------
data "aws_iam_policy_document" "sagemaker_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "sagemaker" {
  name               = "${local.nombre}-sagemaker"
  assume_role_policy = data.aws_iam_policy_document.sagemaker_trust.json
}

# Política gestionada amplia para el demo; en producción conviene acotarla a recursos concretos
resource "aws_iam_role_policy_attachment" "sagemaker_full" {
  role       = aws_iam_role.sagemaker.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess"
}

data "aws_iam_policy_document" "acceso_bucket" {
  statement {
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket"]
    resources = [aws_s3_bucket.ml.arn, "${aws_s3_bucket.ml.arn}/*"]
  }
  statement {
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "sagemaker_bucket" {
  name   = "acceso-bucket-ml"
  role   = aws_iam_role.sagemaker.id
  policy = data.aws_iam_policy_document.acceso_bucket.json
}

# ---------- Rol de AWS Glue ----------
data "aws_iam_policy_document" "glue_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["glue.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "glue" {
  name               = "${local.nombre}-glue"
  assume_role_policy = data.aws_iam_policy_document.glue_trust.json
}

resource "aws_iam_role_policy_attachment" "glue_service" {
  role       = aws_iam_role.glue.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSGlueServiceRole"
}

resource "aws_iam_role_policy" "glue_bucket" {
  name   = "acceso-bucket-ml"
  role   = aws_iam_role.glue.id
  policy = data.aws_iam_policy_document.acceso_bucket.json
}

# ---------- Rol para que EventBridge inicie el SageMaker Pipeline ----------
data "aws_iam_policy_document" "events_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "events" {
  count              = var.habilitar_reentrenamiento ? 1 : 0
  name               = "${local.nombre}-events"
  assume_role_policy = data.aws_iam_policy_document.events_trust.json
}

resource "aws_iam_role_policy" "events_pipeline" {
  count = var.habilitar_reentrenamiento ? 1 : 0
  name  = "iniciar-pipeline"
  role  = aws_iam_role.events[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["sagemaker:StartPipelineExecution"]
      Resource = "arn:aws:sagemaker:${var.region}:${data.aws_caller_identity.actual.account_id}:pipeline/riesgo-crediticio-pipeline"
    }]
  })
}
