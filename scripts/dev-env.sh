   # usage: source scripts/dev-env.sh   (run from the repo root)
   pkill -f "kubectl port-forward" 2>/dev/null
   kubectl port-forward -n pipeline svc/minio 9000:9000 >/dev/null 2>&1 &
   kubectl port-forward -n pipeline svc/mlflow 5000:5000 >/dev/null 2>&1 &
   export AWS_ACCESS_KEY_ID=$(kubectl get secret minio-creds -n pipeline -o jsonpath='{.data.AWS_ACCESS_KEY_ID}' | base64 -d)
   export AWS_SECRET_ACCESS_KEY=$(kubectl get secret minio-creds -n pipeline -o jsonpath='{.data.AWS_SECRET_ACCESS_KEY}' | base64 -d)
   export MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
   export MLFLOW_TRACKING_URI=http://localhost:5000
   sleep 2   # give the forwards time to bind