# Rubric API - Quick Start Guide

Get your backend API running in 5 minutes!

## 🚀 Quick Start (3 Options)

### Option 1: Docker (Easiest)

```bash
# Start the API server
docker-compose up --build

# API is now running at http://localhost:8000
# Open http://localhost:8000/docs for interactive API documentation
```

### Option 2: Local Python

```bash
# Install dependencies
pip install -r api/requirements.txt

# Start the server
./api/start.sh

# Or manually:
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

### Option 3: Quick Test

```bash
# Install and start in one command
pip install fastapi uvicorn[standard] pydantic python-multipart && \
python -m uvicorn api.server:app --reload
```

## ✅ Verify It's Working

### 1. Check Health
```bash
curl http://localhost:8000/health
```

Expected response:
```json
{"status": "healthy", "worker_running": true}
```

### 2. View API Documentation
Open in your browser:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### 3. Run Test Suite
```bash
python api/test_api.py
```

## 📤 Your First Request

### Using cURL

```bash
# Upload a model and start conversion
curl -X POST http://localhost:8000/jobs \
  -F "file=@models/cube.glb" \
  -F "studs=64" \
  -F "catalog=popup"

# Response:
# {"job_id": "abc-123-def", "status": "pending", "created_at": "..."}

# Check job status
curl http://localhost:8000/jobs/abc-123-def

# Download result when finished
curl http://localhost:8000/jobs/abc-123-def/result -o model.ldr
```

### Using the Frontend Example

```bash
# Open the example frontend
open api/examples/frontend-example.html

# Or start a simple HTTP server:
python -m http.server 8080 --directory api/examples
# Then open http://localhost:8080/frontend-example.html
```

## 🔧 Configuration

### Change Port

```bash
# Local
python -m uvicorn api.server:app --host 0.0.0.0 --port 3000

# Docker
# Edit docker-compose.yml: ports: ["3000:8000"]
```

### CORS Settings

Edit `api/server.py`:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://yourdomain.com"],  # Specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

## 📁 Project Structure

```
api/
├── server.py              # FastAPI server
├── job_manager.py         # Job queue and processing
├── pipeline.py            # Rubric pipeline wrapper
├── models.py              # Pydantic data models
├── requirements.txt       # Python dependencies
├── start.sh              # Startup script
├── test_api.py           # Test suite
├── data/                 # Data directory (created automatically)
│   ├── uploads/          # Uploaded mesh files
│   └── outputs/          # Generated LDR files
├── jobs.db               # SQLite database (created automatically)
├── examples/
│   └── frontend-example.html  # Frontend integration example
└── README.md             # Full documentation
```

## 🔍 Troubleshooting

### "Connection refused"
- Make sure the server is running: `curl http://localhost:8000/health`
- Check if port 8000 is already in use: `lsof -i :8000`

### "Module not found"
```bash
# Install all dependencies
pip install -e .
pip install -r api/requirements.txt
```

### "Catalog not found"
- Make sure you're in the project root directory
- Verify `catalogs/` directory exists with JSON files
- Use valid catalog names: `popup`, `basic_standard`, `basic_1x1`

### Job stuck in "pending"
- Check server logs for errors
- Verify worker is running: `curl http://localhost:8000/health`
- Restart the server

## 🎯 Next Steps

1. **Test the API**: Run `python api/test_api.py`
2. **Try the frontend**: Open `api/examples/frontend-example.html`
3. **Read full docs**: See `api/README.md`
4. **Integrate with your app**: Use the API endpoints in your frontend

## 📚 API Endpoints Summary

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/jobs` | Upload file and start conversion |
| GET | `/jobs/{job_id}` | Check job status |
| GET | `/jobs/{job_id}/result` | Download LDR file |
| GET | `/jobs` | List all jobs |
| DELETE | `/jobs/{job_id}` | Delete a job |
| GET | `/health` | Health check |

## 💡 Tips

- **Processing time**: Small models (32 studs) take ~30-60 seconds
- **File size**: Keep models under 50MB for best performance
- **Polling**: Check job status every 2-3 seconds
- **Cleanup**: Delete old jobs to save disk space

## 🆘 Need Help?

- Full documentation: `api/README.md`
- API docs: http://localhost:8000/docs
- Test script: `python api/test_api.py`
- Issues: Open an issue on GitHub

---

**Ready to build?** Start the server and open the example frontend! 🎉

