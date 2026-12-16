param(
    [int]$ApiPort = 8000,
    [int]$UiPort = 8501
)

$env:USE_TF = "0"
$env:TRANSFORMERS_NO_TF = "1"

Write-Host "Starting FastAPI backend on http://127.0.0.1:$ApiPort (docs at /docs)..."
$apiProc = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "$ApiPort" -PassThru -NoNewWindow

Write-Host "Starting Streamlit UI on http://127.0.0.1:$UiPort..."
try {
    python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port $UiPort --server.headless true
}
finally {
    if ($apiProc -and -not $apiProc.HasExited) {
        Write-Host "Stopping FastAPI backend..."
        Stop-Process -Id $apiProc.Id -Force
    }
}
