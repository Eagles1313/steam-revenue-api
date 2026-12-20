#!/usr/bin/env bash
# Deploy the Steam revenue API to Azure App Service (Linux).
#
# Run it from Azure Cloud Shell (Bash) inside the project folder:
#     bash deploy_azure.sh                 # Canada Central, B1 plan
#     bash deploy_azure.sh eastus          # a different region
#     bash deploy_azure.sh canadacentral F1   # free tier (sleeps when idle, no scale-out)
#
# Running it again redeploys the same app with the same API key.

set -euo pipefail

LOCATION="${1:-canadacentral}"
SKU="${2:-B1}"
RG="steam-revenue-rg"
PLAN="steam-revenue-plan"
STATE_FILE="$HOME/.steam_api_deploy"

trap 'echo; echo "!! Something failed (see the error above)."; echo "   If it mentions a policy, region or RequestDisallowedByAzure, your student subscription"; echo "   does not allow this region. Try another one, e.g.:  bash deploy_azure.sh eastus"' ERR

# keep the same app name and API key across reruns
if [[ -f "$STATE_FILE" ]]; then source "$STATE_FILE"; fi
APP="${APP:-steam-revenue-api-$RANDOM}"
API_KEY="${API_KEY:-$(openssl rand -hex 16)}"
printf 'APP=%s\nAPI_KEY=%s\n' "$APP" "$API_KEY" > "$STATE_FILE"
chmod 600 "$STATE_FILE"

echo "==> 1/6 Picking a Python version App Service supports (3.13 preferred, same as training)"
RUNTIMES=$(az webapp list-runtimes --os-type linux -o tsv 2>/dev/null || true)
PY=""
for v in 3.13 3.14 3.12; do
  if echo "$RUNTIMES" | grep -Eiq "python[:|]${v//./\\.}([^0-9]|$)"; then PY="$v"; break; fi
done
PY="${PY:-3.13}"
echo "    using Python $PY"

echo "==> 2/6 Creating resource group $RG and App Service plan ($SKU) in $LOCATION"
az group create --name "$RG" --location "$LOCATION" -o none
az appservice plan create --name "$PLAN" --resource-group "$RG" --location "$LOCATION" \
  --is-linux --sku "$SKU" -o none

echo "==> 3/6 Creating the web app $APP (Python $PY)"
if ! az webapp show --name "$APP" --resource-group "$RG" -o none 2>/dev/null; then
  az webapp create --name "$APP" --resource-group "$RG" --plan "$PLAN" --runtime "PYTHON:$PY" -o none
fi

echo "==> 4/6 Configuring API key, build settings, startup command, HTTPS and health check"
# SCM_DO_BUILD_DURING_DEPLOYMENT=true makes Azure run pip install -r requirements.txt when the zip arrives
az webapp config appsettings set -g "$RG" -n "$APP" \
  --settings API_KEY="$API_KEY" SCM_DO_BUILD_DURING_DEPLOYMENT=true -o none
az webapp config set -g "$RG" -n "$APP" \
  --startup-file "python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2" -o none
az webapp update -g "$RG" -n "$APP" --https-only true -o none
az webapp config set -g "$RG" -n "$APP" --generic-configurations '{"healthCheckPath": "/health"}' -o none
if [[ "$SKU" != "F1" ]]; then
  az webapp config set -g "$RG" -n "$APP" --always-on true -o none   # no cold starts
fi

echo "==> 5/6 Zipping the code and deploying it (Azure installs the requirements, 3 to 6 minutes)"
ZIP_PATH="/tmp/steam-revenue-api-deploy.zip"
rm -f "$ZIP_PATH"
python3 - "$ZIP_PATH" <<'PYZIP'
import os, sys, zipfile
skip_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".azure"}
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as zf:
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for f in files:
            path = os.path.join(root, f)
            zf.write(path, os.path.relpath(path, "."))
PYZIP
az webapp deploy --resource-group "$RG" --name "$APP" --src-path "$ZIP_PATH" --type zip -o none

URL="https://$APP.azurewebsites.net"
echo "==> 6/6 Waiting for $URL to come up (first start can take a couple of minutes)"
for i in $(seq 1 30); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 "$URL/health" || true)
  if [[ "$code" == "200" ]]; then break; fi
  sleep 10
done

echo
echo "--- /health"
curl -s --max-time 30 "$URL/health"; echo
echo "--- /predict with the API key (sample_request.json)"
curl -s --max-time 30 -X POST "$URL/predict" -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" -d @sample_request.json; echo
echo "--- /predict without the key (should be 401)"
curl -s --max-time 30 -o /dev/null -w "HTTP %{http_code}\n" -X POST "$URL/predict" -H "Content-Type: application/json" -d @sample_request.json

cat <<EOF

=====================================================================
 Deployed.
   API:      $URL
   Try it:   $URL/docs   (click Authorize, paste the key)
   API key:  $API_KEY
   (saved in $STATE_FILE so reruns keep the same key)

 If /health didn't return {"status":"ok",...}, watch the logs with:
   az webapp log tail -g $RG -n $APP

 Scale out to 3 instances (load balanced automatically):
   az appservice plan update -g $RG -n $PLAN --number-of-workers 3

 Delete everything after grading:
   az group delete -n $RG --yes
=====================================================================
EOF
