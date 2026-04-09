# Rubric API

REST API for converting 3D meshes to buildable LEGO models. Upload a GLB/GLTF/OBJ file from your frontend and receive a buildable LDR file.

## Features

- 🚀 **Async job processing** - Upload files and check status without blocking
- 📦 **Multiple file format support** - GLB, GLTF, OBJ
- 🎨 **Color matching** - Perceptual color matching to LEGO palette
- 🏗️ **Buildability analysis** - Ensures physical constructability
- 🔧 **Customizable parameters** - Control size, rotation, packing algorithm
- 📊 **Automatic BOM generation** - Get parts list with quantities
- 🐳 **Docker support** - Easy deployment with Docker Compose

## Quick Start

### Option 1: Docker (Recommended)

```bash
# Build and start the API server
docker-compose up --build

# The API will be available at http://localhost:8000
```

### Option 2: Local Development

```bash
# Install dependencies
pip install -e .
pip install fastapi uvicorn[standard] pydantic

# Start the server
python -m uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`

## API Endpoints

### 1. Create Job

**POST** `/jobs`

Upload a 3D mesh file and start a conversion job.

**Request:**
- Content-Type: `multipart/form-data`
- Body parameters:
  - `file` (required): 3D mesh file (.glb, .gltf, .obj)
  - `studs` (optional): Target size in studs (default: 32)
  - `catalog` (optional): Catalog name (default: "popup")
  - `rotate_x` (optional): X-axis rotation in degrees (default: 0)
  - `rotate_y` (optional): Y-axis rotation in degrees (default: 0)
  - `rotate_z` (optional): Z-axis rotation in degrees (default: 0)
  - `max_studs` (optional): Maximum studs in XY dimension (default: 200)
  - `max_plates` (optional): Maximum plates in Z dimension (default: 600)

**Response:**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "pending",
  "created_at": "2024-01-15T10:30:00.000Z"
}
```

**Example (cURL):**
```bash
curl -X POST http://localhost:8000/jobs \
  -F "file=@model.glb" \
  -F "studs=64" \
  -F "catalog=popup" \
  -F "rotate_x=90"
```

**Example (JavaScript):**
```javascript
const formData = new FormData();
formData.append('file', fileInput.files[0]);
formData.append('studs', 64);
formData.append('catalog', 'popup');
formData.append('rotate_x', 90);

const response = await fetch('http://localhost:8000/jobs', {
  method: 'POST',
  body: formData
});

const data = await response.json();
console.log('Job ID:', data.job_id);
```

**Example (Python):**
```python
import requests

with open('model.glb', 'rb') as f:
    files = {'file': f}
    data = {
        'studs': 64,
        'catalog': 'popup',
        'rotate_x': 90
    }
    response = requests.post('http://localhost:8000/jobs', files=files, data=data)
    job = response.json()
    print(f"Job ID: {job['job_id']}")
```

---

### 2. Get Job Status

**GET** `/jobs/{job_id}`

Check the status of a job.

**Response:**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "processing",
  "created_at": "2024-01-15T10:30:00.000Z",
  "started_at": "2024-01-15T10:30:05.000Z",
  "finished_at": null,
  "error": null,
  "progress": "Packing bricks...",
  "result": null
}
```

**Status Values:**
- `pending` - Job is queued and waiting to be processed
- `processing` - Job is currently being processed
- `finished` - Job completed successfully, LDR file is ready
- `failed` - Job failed, see `error` field for details

**Example:**
```javascript
async function checkJobStatus(jobId) {
  const response = await fetch(`http://localhost:8000/jobs/${jobId}`);
  const job = await response.json();

  if (job.status === 'finished') {
    console.log('Job complete! Downloading LDR...');
    window.location.href = `http://localhost:8000/jobs/${jobId}/result`;
  } else if (job.status === 'failed') {
    console.error('Job failed:', job.error);
  } else {
    console.log('Status:', job.status, '-', job.progress);
    // Poll again in 2 seconds
    setTimeout(() => checkJobStatus(jobId), 2000);
  }
}
```

---

### 3. Download Result (LDR File)

**GET** `/jobs/{job_id}/result`

Download the generated LDR file for a completed job.

**Response:**
- Content-Type: `application/x-ldraw`
- Body: LDR file content

**Example:**
```javascript
// Download LDR file
const response = await fetch(`http://localhost:8000/jobs/${jobId}/result`);
const blob = await response.blob();
const url = window.URL.createObjectURL(blob);
const a = document.createElement('a');
a.href = url;
a.download = 'model.ldr';
a.click();
```

---

### 4. List All Jobs

**GET** `/jobs?limit=100&offset=0`

List all jobs with pagination.

**Query Parameters:**
- `limit` (optional): Number of jobs to return (default: 100)
- `offset` (optional): Number of jobs to skip (default: 0)

**Response:**
```json
{
  "jobs": [
    {
      "job_id": "550e8400-e29b-41d4-a716-446655440000",
      "status": "finished",
      "created_at": "2024-01-15T10:30:00.000Z",
      "started_at": "2024-01-15T10:30:05.000Z",
      "finished_at": "2024-01-15T10:35:20.000Z",
      "error": null,
      "progress": "Complete",
      "result": {
        "part_count": 7328,
        "processing_time_seconds": 315.2
      }
    }
  ],
  "total": 42
}
```

---

### 5. Delete Job

**DELETE** `/jobs/{job_id}`

Delete a job and all associated files.

**Response:**
```json
{
  "status": "success",
  "message": "Job 550e8400-e29b-41d4-a716-446655440000 deleted"
}
```

---

### 6. Health Check

**GET** `/health`

Check if the API server is running.

**Response:**
```json
{
  "status": "healthy",
  "worker_running": true
}
```

---

## Available Catalogs

The API supports the following catalogs (specify with the `catalog` parameter):

- **`popup`** - Standard popup catalog with bricks, plates, and slopes (recommended)
- **`basic_standard`** - Basic standard LEGO parts
- **`basic_1x1`** - Only 1×1 bricks and plates (fast, simple)
- **`basic_2x2`** - 2×2 bricks and plates
- **`multipass_with_slopes`** - Advanced catalog with slope support

## Frontend Integration Example

Here's a complete React example for integrating the API:

```jsx
import React, { useState } from 'react';

function LegoConverter() {
  const [file, setFile] = useState(null);
  const [jobId, setJobId] = useState(null);
  const [status, setStatus] = useState(null);
  const [progress, setProgress] = useState('');

  const handleFileChange = (e) => {
    setFile(e.target.files[0]);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();

    const formData = new FormData();
    formData.append('file', file);
    formData.append('studs', 64);
    formData.append('catalog', 'popup');

    const response = await fetch('http://localhost:8000/jobs', {
      method: 'POST',
      body: formData
    });

    const data = await response.json();
    setJobId(data.job_id);
    setStatus(data.status);

    // Start polling for status
    pollStatus(data.job_id);
  };

  const pollStatus = async (id) => {
    const response = await fetch(`http://localhost:8000/jobs/${id}`);
    const job = await response.json();

    setStatus(job.status);
    setProgress(job.progress || '');

    if (job.status === 'finished') {
      // Job complete, download LDR
      window.location.href = `http://localhost:8000/jobs/${id}/result`;
    } else if (job.status === 'failed') {
      alert(`Job failed: ${job.error}`);
    } else {
      // Still processing, poll again in 2 seconds
      setTimeout(() => pollStatus(id), 2000);
    }
  };

  return (
    <div>
      <h1>3D to LEGO Converter</h1>

      <form onSubmit={handleSubmit}>
        <input
          type="file"
          accept=".glb,.gltf,.obj"
          onChange={handleFileChange}
          required
        />
        <button type="submit" disabled={!file}>
          Convert to LEGO
        </button>
      </form>

      {jobId && (
        <div>
          <p>Job ID: {jobId}</p>
          <p>Status: {status}</p>
          {progress && <p>Progress: {progress}</p>}
        </div>
      )}
    </div>
  );
}

export default LegoConverter;
```

## Architecture

```
┌─────────────┐
│  Frontend   │
│  (React)    │
└──────┬──────┘
       │ HTTP
       ▼
┌─────────────────────────────────────┐
│         FastAPI Server              │
│  ┌──────────────────────────────┐   │
│  │  REST API Endpoints          │   │
│  │  - POST /jobs                │   │
│  │  - GET /jobs/{id}            │   │
│  │  - GET /jobs/{id}/result     │   │
│  └──────────────────────────────┘   │
│               │                      │
│               ▼                      │
│  ┌──────────────────────────────┐   │
│  │      Job Manager             │   │
│  │  - Queue management          │   │
│  │  - SQLite database           │   │
│  │  - File storage              │   │
│  └──────────────────────────────┘   │
│               │                      │
│               ▼                      │
│  ┌──────────────────────────────┐   │
│  │   Background Worker Thread   │   │
│  │  - Processes jobs from queue │   │
│  │  - Runs Rubric pipeline      │   │
│  └──────────────────────────────┘   │
└─────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│      Rubric Pipeline                │
│  1. Load mesh & catalog             │
│  2. Voxelize                        │
│  3. Pack bricks                     │
│  4. Color matching                  │
│  5. Buildability analysis           │
│  6. Export LDR + BOM                │
└─────────────────────────────────────┘
```

## File Storage

```
api/
├── data/
│   ├── uploads/          # Uploaded mesh files
│   │   └── {job_id}/
│   │       └── model.glb
│   └── outputs/          # Generated results
│       └── {job_id}/
│           ├── model.ldr
│           ├── bom.csv
│           └── metadata.json
└── jobs.db               # SQLite database for job tracking
```

## Error Handling

The API returns standard HTTP status codes:

- **200 OK** - Request succeeded
- **400 Bad Request** - Invalid input (e.g., wrong file type, missing catalog)
- **404 Not Found** - Job not found
- **500 Internal Server Error** - Server error during processing

Error responses include details:
```json
{
  "detail": "Invalid file type. Allowed: .glb, .gltf, .obj"
}
```

## Performance Considerations

- **Processing time**: Varies based on model complexity and target size
  - Small models (32 studs): 30-60 seconds
  - Medium models (64 studs): 2-5 minutes
  - Large models (128 studs): 10-20 minutes

- **Concurrent jobs**: The worker processes one job at a time. For production use with multiple concurrent users, consider:
  - Using Celery with Redis for distributed job processing
  - Running multiple worker instances
  - Implementing job priority queues

## Production Deployment

### Environment Variables

```bash
# .env file
API_HOST=0.0.0.0
API_PORT=8000
CORS_ORIGINS=https://yourdomain.com
MAX_UPLOAD_SIZE=100MB
```

### Nginx Reverse Proxy

```nginx
server {
    listen 80;
    server_name api.yourdomain.com;

    client_max_body_size 100M;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

### Docker Production Setup

```yaml
# docker-compose.prod.yml
version: '3.8'

services:
  rubric-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./api/data:/app/api/data
      - ./catalogs:/app/catalogs
    environment:
      - PYTHONUNBUFFERED=1
      - CORS_ORIGINS=https://yourdomain.com
    restart: always
    deploy:
      resources:
        limits:
          cpus: '4'
          memory: 8G
```

## API Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

These provide interactive API documentation where you can test endpoints directly.

## Troubleshooting

### Job stuck in "pending" status
- Check if the worker thread is running: `GET /health`
- Check server logs for errors
- Restart the server: `docker-compose restart`

### "Catalog not found" error
- Ensure the catalog exists in the `catalogs/` directory
- Use one of the supported catalog names: popup, basic_standard, basic_1x1, etc.

### Upload fails
- Check file size (default limit: 100MB)
- Verify file format (.glb, .gltf, .obj)
- Check CORS settings if calling from browser

### Job fails during processing
- Check the job status for error details: `GET /jobs/{job_id}`
- Common issues:
  - Model too complex (reduce `studs` parameter)
  - Non-manifold mesh (repair in Blender)
  - Missing textures (for OBJ files)

## License

See main project LICENSE file.

## Support

For issues and questions, please open an issue on GitHub.

