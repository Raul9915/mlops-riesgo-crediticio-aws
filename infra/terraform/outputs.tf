output "bucket" {
  value = aws_s3_bucket.ml.id
}

output "sagemaker_role_arn" {
  value = aws_iam_role.sagemaker.arn
}

output "ecr_repository_url" {
  value = aws_ecr_repository.inferencia.repository_url
}

output "glue_job" {
  value = aws_glue_job.features.name
}

output "model_package_group" {
  value = aws_sagemaker_model_package_group.riesgo.model_package_group_name
}

output "eks_cluster_name" {
  value = var.habilitar_eks ? module.eks[0].cluster_name : null
}
