#!/usr/bin/env python3
"""
Test script for Rubric API.

Tests the complete workflow:
1. Start API server
2. Upload a test file
3. Poll job status
4. Download result
"""

import requests
import time
import sys
from pathlib import Path


API_URL = "http://localhost:8000"


def test_health():
    """Test health endpoint."""
    print("Testing health endpoint...")
    response = requests.get(f"{API_URL}/health")
    assert response.status_code == 200
    data = response.json()
    print(f"✓ Health check: {data}")
    assert data["status"] == "healthy"
    assert data["worker_running"] == True


def test_create_job():
    """Test job creation with file upload."""
    print("\nTesting job creation...")

    # Find a test GLB file
    test_file = Path("models/cube.glb")
    if not test_file.exists():
        print(f"✗ Test file not found: {test_file}")
        print("  Please ensure models/cube.glb exists")
        sys.exit(1)

    with open(test_file, "rb") as f:
        files = {"file": f}
        data = {
            "studs": 32,
            "catalog": "popup",
            "rotate_x": 0,
        }
        response = requests.post(f"{API_URL}/jobs", files=files, data=data)

    assert response.status_code == 200
    job = response.json()
    print(f"✓ Job created: {job['job_id']}")
    print(f"  Status: {job['status']}")

    return job["job_id"]


def test_get_job_status(job_id):
    """Test getting job status."""
    print(f"\nPolling job status for {job_id}...")

    max_attempts = 60  # 2 minutes max
    attempt = 0

    while attempt < max_attempts:
        response = requests.get(f"{API_URL}/jobs/{job_id}")
        assert response.status_code == 200
        job = response.json()

        status = job["status"]
        progress = job.get("progress", "")

        print(f"  [{attempt+1}] Status: {status} - {progress}")

        if status == "finished":
            print(f"✓ Job completed successfully!")
            print(f"  Part count: {job['result'].get('results', {}).get('part_count', 'N/A')}")
            return True
        elif status == "failed":
            print(f"✗ Job failed: {job.get('error', 'Unknown error')}")
            return False

        time.sleep(2)
        attempt += 1

    print(f"✗ Job did not complete within {max_attempts * 2} seconds")
    return False


def test_download_result(job_id):
    """Test downloading the LDR result."""
    print(f"\nDownloading result for {job_id}...")

    response = requests.get(f"{API_URL}/jobs/{job_id}/result")
    assert response.status_code == 200

    # Save to file
    output_file = Path("test_output.ldr")
    with open(output_file, "wb") as f:
        f.write(response.content)

    print(f"✓ Downloaded result to {output_file}")
    print(f"  File size: {output_file.stat().st_size} bytes")

    # Verify it's an LDR file
    with open(output_file, "r") as f:
        first_line = f.readline()
        assert first_line.startswith("0"), "Not a valid LDR file"

    print(f"✓ LDR file is valid")


def test_list_jobs():
    """Test listing all jobs."""
    print("\nTesting job list...")

    response = requests.get(f"{API_URL}/jobs?limit=10")
    assert response.status_code == 200
    data = response.json()

    print(f"✓ Found {data['total']} total jobs")
    print(f"  Showing {len(data['jobs'])} jobs:")
    for job in data['jobs'][:3]:
        print(f"    - {job['job_id']}: {job['status']}")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Rubric API Test Suite")
    print("=" * 60)

    try:
        # Test 1: Health check
        test_health()

        # Test 2: Create job
        job_id = test_create_job()

        # Test 3: Poll status until complete
        success = test_get_job_status(job_id)

        if not success:
            print("\n✗ Test suite failed: Job did not complete successfully")
            sys.exit(1)

        # Test 4: Download result
        test_download_result(job_id)

        # Test 5: List jobs
        test_list_jobs()

        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)

    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        sys.exit(1)
    except requests.exceptions.ConnectionError:
        print(f"\n✗ Could not connect to API at {API_URL}")
        print("  Make sure the server is running:")
        print("    python -m uvicorn api.server:app --host 0.0.0.0 --port 8000")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

