#!/usr/bin/env bash
# usage: ./run_docker.sh [cpu|gpu]
PROFILE=${1:-cpu}
xhost +local:docker
docker compose --profile "$PROFILE" up -d
docker exec -it tarmass bash
