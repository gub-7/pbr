"""Job queue and management system for Rubric API."""

import json
import logging
import queue
import sqlite3
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from api.models import JobStatus

logger = logging.getLogger("rubric.api")


class Job:
    """Represents a processing job."""

    def __init__(
        self,
        job_id: str,
        mesh_path: str,
        catalog: str,
        params: dict,
        status: JobStatus = JobStatus.PENDING,
        created_at: Optional[datetime] = None,
        started_at: Optional[datetime] = None,
        finished_at: Optional[datetime] = None,
        error: Optional[str] = None,
        progress: Optional[str] = None,
        result: Optional[dict] = None,
    ):
        self.job_id = job_id
        self.mesh_path = mesh_path
        self.catalog = catalog
        self.params = params
        self.status = status
        self.created_at = created_at or datetime.utcnow()
        self.started_at = started_at
        self.finished_at = finished_at
        self.error = error
        self.progress = progress
        self.result = result

    def to_dict(self) -> dict:
        """Convert job to dictionary."""
        return {
            "job_id": self.job_id,
            "mesh_path": self.mesh_path,
            "catalog": self.catalog,
            "params": self.params,
            "status": self.status.value,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "error": self.error,
            "progress": self.progress,
            "result": self.result,
        }


class JobManager:
    """Manages job queue and processing."""

    def __init__(self, db_path: str = "api/jobs.db", data_dir: str = "api/data"):
        self.db_path = Path(db_path)
        self.data_dir = Path(data_dir)
        self.uploads_dir = self.data_dir / "uploads"
        self.outputs_dir = self.data_dir / "outputs"
        self.catalogs_dir = Path("catalogs")

        # Create directories
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        # Initialize database
        self._init_db()

        # Job queue
        self.job_queue: queue.Queue = queue.Queue()
        self.worker_thread: Optional[threading.Thread] = None
        self.running = False

    def _init_db(self):
        """Initialize SQLite database."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                mesh_path TEXT NOT NULL,
                catalog TEXT NOT NULL,
                params TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                error TEXT,
                progress TEXT,
                result TEXT
            )
        """
        )
        conn.commit()
        conn.close()

    def start_worker(self):
        """Start background worker thread."""
        if self.running:
            logger.warning("Worker already running")
            return

        self.running = True
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()
        logger.info("Job worker thread started")

    def stop_worker(self):
        """Stop background worker thread."""
        self.running = False
        if self.worker_thread:
            self.worker_thread.join(timeout=5)
        logger.info("Job worker thread stopped")

    def create_job(
        self, mesh_path: str, catalog: str, params: dict
    ) -> Job:
        """Create a new job and add to queue."""
        job_id = str(uuid.uuid4())
        job = Job(
            job_id=job_id,
            mesh_path=mesh_path,
            catalog=catalog,
            params=params,
            status=JobStatus.PENDING,
        )

        # Save to database
        self._save_job(job)

        # Add to queue
        self.job_queue.put(job)
        logger.info(f"Created job {job_id}")

        return job

    def get_job(self, job_id: str) -> Optional[Job]:
        """Get job by ID."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return self._row_to_job(row)

    def list_jobs(self, limit: int = 100, offset: int = 0) -> tuple[list[Job], int]:
        """List all jobs with pagination."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        # Get total count
        cursor.execute("SELECT COUNT(*) FROM jobs")
        total = cursor.fetchone()[0]

        # Get jobs
        cursor.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        rows = cursor.fetchall()
        conn.close()

        jobs = [self._row_to_job(row) for row in rows]
        return jobs, total

    def get_output_path(self, job_id: str) -> Optional[Path]:
        """Get path to job output LDR file."""
        output_dir = self.outputs_dir / job_id
        ldr_files = list(output_dir.glob("*.ldr"))
        if ldr_files:
            return ldr_files[0]
        return None

    def _save_job(self, job: Job):
        """Save job to database."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO jobs
            (job_id, mesh_path, catalog, params, status, created_at, started_at, finished_at, error, progress, result)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                job.job_id,
                job.mesh_path,
                job.catalog,
                json.dumps(job.params),
                job.status.value,
                job.created_at.isoformat() if job.created_at else None,
                job.started_at.isoformat() if job.started_at else None,
                job.finished_at.isoformat() if job.finished_at else None,
                job.error,
                job.progress,
                json.dumps(job.result) if job.result else None,
            ),
        )
        conn.commit()
        conn.close()

    def _row_to_job(self, row: tuple) -> Job:
        """Convert database row to Job object."""
        return Job(
            job_id=row[0],
            mesh_path=row[1],
            catalog=row[2],
            params=json.loads(row[3]),
            status=JobStatus(row[4]),
            created_at=datetime.fromisoformat(row[5]) if row[5] else None,
            started_at=datetime.fromisoformat(row[6]) if row[6] else None,
            finished_at=datetime.fromisoformat(row[7]) if row[7] else None,
            error=row[8],
            progress=row[9],
            result=json.loads(row[10]) if row[10] else None,
        )

    def _worker_loop(self):
        """Main worker loop - processes jobs from queue."""
        logger.info("Worker loop started")

        while self.running:
            try:
                # Get job from queue with timeout
                try:
                    job = self.job_queue.get(timeout=1)
                except queue.Empty:
                    continue

                # Process job
                self._process_job(job)

            except Exception as e:
                logger.error(f"Worker loop error: {e}")
                logger.error(traceback.format_exc())

        logger.info("Worker loop stopped")

    def _process_job(self, job: Job):
        """Process a single job."""
        logger.info(f"Processing job {job.job_id}")

        # Update status to processing
        job.status = JobStatus.PROCESSING
        job.started_at = datetime.utcnow()
        job.progress = "Starting processing..."
        self._save_job(job)

        try:
            # Import here to avoid circular imports
            from api.pipeline import run_pipeline

            # Prepare catalog path
            catalog_path = self.catalogs_dir / f"{job.catalog}.json"
            if not catalog_path.exists():
                raise FileNotFoundError(f"Catalog not found: {catalog_path}")

            # Prepare output directory
            output_dir = self.outputs_dir / job.job_id
            output_dir.mkdir(parents=True, exist_ok=True)

            # Update progress
            job.progress = "Loading mesh and catalog..."
            self._save_job(job)

            # Run the pipeline
            logger.info(f"Running pipeline for job {job.job_id}")
            logger.info(f"  Mesh: {job.mesh_path}")
            logger.info(f"  Catalog: {catalog_path}")
            logger.info(f"  Output: {output_dir}")
            logger.info(f"  Params: {job.params}")

            result = run_pipeline(
                mesh_path=job.mesh_path,
                catalog_path=str(catalog_path),
                output_dir=str(output_dir),
                studs=job.params.get("studs", 32),
                rotate_x=job.params.get("rotate_x", 0),
                rotate_y=job.params.get("rotate_y", 0),
                rotate_z=job.params.get("rotate_z", 0),
                max_studs=job.params.get("max_studs", 200),
                max_plates=job.params.get("max_plates", 600),
                verbose=False,
            )

            # Job completed successfully
            job.status = JobStatus.FINISHED
            job.finished_at = datetime.utcnow()
            job.progress = "Complete"
            job.result = result if result else {"status": "success"}
            self._save_job(job)

            logger.info(f"Job {job.job_id} completed successfully")

        except Exception as e:
            # Job failed
            job.status = JobStatus.FAILED
            job.finished_at = datetime.utcnow()
            job.error = str(e)
            job.progress = "Failed"
            self._save_job(job)

            logger.error(f"Job {job.job_id} failed: {e}")
            logger.error(traceback.format_exc())

