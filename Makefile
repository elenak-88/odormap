run_api:
	uv run uvicorn api.app:app

docker_build:
	docker build -t ${IMAGE_NAME} .

artifact_build_repo:
	gcloud artifacts repositories create ${DOCKER_REPO_NAME} \
		--repository-format=docker \
		--location=${GCP_REGION} \
		--description="Repository for storing Docker images"

docker_build_artifact:
# 	docker build --platform linux/amd64 --provenance=false -t ${GAR_IMAGE_NAME}:prod .
	docker build -t ${GAR_IMAGE_NAME}:prod .

docker_run:
	docker run -p 8111:8000 ${IMAGE_NAME}

docker_push:
	docker push ${GAR_IMAGE_NAME}:prod

ggc_deploy:
	gcloud run deploy \
		--image ${GAR_IMAGE_NAME}:prod \
		--region ${GCP_REGION}\
		--memory 2Gi\
		--cpu 2
