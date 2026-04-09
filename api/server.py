"""FastAPI server for Rubric API."""

import logging
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from api.job_manager import JobManager
from api.models import (
    JobCreateRequest,
    JobCreateResponse,
    JobListResponse,
    JobStatus,
    JobStatusResponse,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rubric.api")

# Create FastAPI app
app = FastAPI(
    title="Rubric API",
    description="REST API for converting 3D meshes to buildable LEGO models",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize job manager
job_manager = JobManager()


@app.on_event("startup")
async def startup_event():
    """Start background worker on startup."""
    logger.info("Starting Rubric API server")
    job_manager.start_worker()


@app.on_event("shutdown")
async def shutdown_event():
    """Stop background worker on shutdown."""
    logger.info("Stopping Rubric API server")
    job_manager.stop_worker()


@app.get("/")
async def root():
    """Root endpoint - API information."""
    return {
        "name": "Rubric API",
        "version": "1.0.0",
        "description": "REST API for converting 3D meshes to buildable LEGO models",
        "endpoints": {
            "POST /jobs": "Create a new job",
            "GET /jobs": "List all jobs",
            "GET /jobs/{job_id}": "Get job status",
            "GET /jobs/{job_id}/result": "Download LDR file",
            "DELETE /jobs/{job_id}": "Delete a job",
        },
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "worker_running": job_manager.running}


@app.post("/jobs", response_model=JobCreateResponse)
async def create_job(
    file: UploadFile = File(..., description="3D mesh file (.glb, .gltf, .obj)"),
    studs: Optional[int] = Form(32, description="Target size in studs"),
    catalog: Optional[str] = Form("popup", description="Catalog name"),
    rotate_x: Optional[float] = Form(0, description="Rotation around X axis in degrees"),
    rotate_y: Optional[float] = Form(0, description="Rotation around Y axis in degrees"),
    rotate_z: Optional[float] = Form(0, description="Rotation around Z axis in degrees"),
    max_studs: Optional[int] = Form(200, description="Maximum studs in any XY dimension"),
    max_plates: Optional[int] = Form(600, description="Maximum plates in Z dimension"),
):
    """
    Create a new job to convert a 3D mesh to LEGO model.

    Upload a 3D mesh file (GLB, GLTF, or OBJ) and specify processing parameters.
    The job will be queued and processed asynchronously.

    Returns a job ID that can be used to check status and retrieve results.
    """
    try:
        # Validate file extension
        allowed_extensions = [".glb", ".gltf", ".obj"]
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type. Allowed: {', '.join(allowed_extensions)}",
            )

        # Validate catalog exists
        catalog_path = Path("catalogs") / f"{catalog}.json"
        if not catalog_path.exists():
            raise HTTPException(
                status_code=400,
                detail=f"Catalog '{catalog}' not found. Available catalogs: popup, basic_standard, basic_1x1, basic_2x2, multipass_with_slopes",
            )

        # Save uploaded file
        job_id = None
        upload_path = None

        try:
            # Create temporary job ID for upload
            import uuid
            temp_id = str(uuid.uuid4())
            upload_dir = job_manager.uploads_dir / temp_id
            upload_dir.mkdir(parents=True, exist_ok=True)
            upload_path = upload_dir / file.filename

            # Save file
            with open(upload_path, "wb") as f:
                shutil.copyfileobj(file.file, f)

            logger.info(f"Saved uploaded file to {upload_path}")

            # Create job
            params = {
                "studs": studs,
                "rotate_x": rotate_x,
                "rotate_y": rotate_y,
                "rotate_z": rotate_z,
                "max_studs": max_studs,
                "max_plates": max_plates,
            }

            job = job_manager.create_job(
                mesh_path=str(upload_path),
                catalog=catalog,
                params=params,
            )

            return JobCreateResponse(
                job_id=job.job_id,
                status=job.status,
                created_at=job.created_at,
            )

        except Exception as e:
            # Clean up on error
            if upload_path and upload_path.exists():
                upload_path.unlink()
            raise

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/jobs", response_model=JobListResponse)
async def list_jobs(limit: int = 100, offset: int = 0):
    """
    List all jobs with pagination.

    Returns a list of jobs ordered by creation time (newest first).
    """
    try:
        jobs, total = job_manager.list_jobs(limit=limit, offset=offset)

        job_responses = [
            JobStatusResponse(
                job_id=job.job_id,
                status=job.status,
                created_at=job.created_at,
                started_at=job.started_at,
                finished_at=job.finished_at,
                error=job.error,
                progress=job.progress,
                result=job.result,
            )
            for job in jobs
        ]

        return JobListResponse(jobs=job_responses, total=total)

    except Exception as e:
        logger.error(f"Error listing jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """
    Get the status of a specific job.

    Returns detailed information about the job including status, progress,
    and error messages if applicable.
    """
    try:
        job = job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        return JobStatusResponse(
            job_id=job.job_id,
            status=job.status,
            created_at=job.created_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            error=job.error,
            progress=job.progress,
            result=job.result,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/jobs/{job_id}/result")
async def get_job_result(job_id: str):
    """
    Download the LDR file for a completed job.

    Returns the generated LDR file if the job has finished successfully.
    Returns 404 if the job doesn't exist or hasn't finished yet.
    """
    try:
        # Check job exists and is finished
        job = job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        if job.status != JobStatus.FINISHED:
            raise HTTPException(
                status_code=400,
                detail=f"Job is not finished yet. Current status: {job.status.value}",
            )

        # Get output file
        output_path = job_manager.get_output_path(job_id)
        if not output_path or not output_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Output file not found. Job may have failed or been cleaned up.",
            )

        # Return file
        return FileResponse(
            path=output_path,
            media_type="application/x-ldraw",
            filename=output_path.name,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job result: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    """
    Delete a job and its associated files.

    Removes the job from the database and deletes all associated files
    (uploaded mesh and generated outputs).
    """
    try:
        # Check job exists
        job = job_manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        # Delete files
        upload_path = Path(job.mesh_path)
        if upload_path.exists():
            # Delete upload directory
            upload_dir = upload_path.parent
            if upload_dir.exists():
                shutil.rmtree(upload_dir)

        # Delete output directory
        output_dir = job_manager.outputs_dir / job_id
        if output_dir.exists():
            shutil.rmtree(output_dir)

        # Delete from database
        import sqlite3
        conn = sqlite3.connect(str(job_manager.db_path))
        cursor = conn.cursor()
        cursor.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
        conn.commit()
        conn.close()

        logger.info(f"Deleted job {job_id}")

        return {"status": "success", "message": f"Job {job_id} deleted"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

