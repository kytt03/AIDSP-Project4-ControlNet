$ErrorActionPreference = "Stop"

python app.py `
  --device cuda `
  --dtype float16 `
  --width 512 `
  --height 512 `
  --host 0.0.0.0 `
  --port 7860
