#!/usr/bin/env bash

ISVC=${1:-sales-model}
NS=sales

while true; do
    clear
    echo "===== SALES MODEL MONITOR ====="
    date

    echo
    echo "===== INFERENCESERVICE ====="
    kubectl get isvc "$ISVC" -n "$NS"

    echo
    echo "===== KNATIVE AUTOSCALER ====="
    kubectl get kpa -n "$NS"

    echo
    echo "===== PODS ====="
    kubectl get pods -n "$NS"

    echo
    echo "===== CPU / MEMORY ====="
    kubectl top pods -n "$NS" --containers 2>/dev/null || true

    sleep 3
done
