"""Data models for the Rubric API."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    """Job status enumeration."""
    PENDING = "pending"
    PROCESSING = "processing"
    FINISHED = "finished"
    FAILED = "failed"


class JobCreateRequest(BaseModel):
    """Request model for creating a new job."""
    studs: Optional[int] = Field(default=32, description="Target size in studs (longest dimension)")
    catalog: Optional[str] = Field(default="popup", description="Catalog name: popup, basic_standard, basic_1x1, etc.")
    rotate_x: Optional[float] = Field(default=0, description="Rotation around X axis in degrees")
    rotate_y: Optional[float] = Field(default=0, description="Rotation around Y axis in degrees")
    rotate_z: Optional[float] = Field(default=0, description="Rotation around Z axis in degrees")
    max_studs: Optional[int] = Field(default=200, description="Maximum studs in any XY dimension")
    max_plates: Optional[int] = Field(default=600, description="Maximum plates in Z dimension")


class JobCreateResponse(BaseModel):
    """Response model for job creation."""
    job_id: str = Field(description="Unique job identifier")
    status: JobStatus = Field(description="Current job status")
    created_at: datetime = Field(description="Job creation timestamp")


class JobStatusResponse(BaseModel):
    """Response model for job status."""
    job_id: str = Field(description="Unique job identifier")
    status: JobStatus = Field(description="Current job status")
    created_at: datetime = Field(description="Job creation timestamp")
    started_at: Optional[datetime] = Field(default=None, description="Job start timestamp")
    finished_at: Optional[datetime] = Field(default=None, description="Job completion timestamp")
    error: Optional[str] = Field(default=None, description="Error message if job failed")
    progress: Optional[str] = Field(default=None, description="Current progress description")
    result: Optional[dict] = Field(default=None, description="Job result metadata")


class JobListResponse(BaseModel):
    """Response model for listing jobs."""
    jobs: list[JobStatusResponse] = Field(description="List of jobs")
    total: int = Field(description="Total number of jobs")

