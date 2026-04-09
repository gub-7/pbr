"""Catalog caching and versioning utilities.

From TDD §22 Phase 9.7: Compiled catalog caching and versioning

This module provides:
- Catalog caching to disk
- Version tracking
- Cache invalidation
- Fast catalog loading
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import json
import hashlib
import pickle
import time


# ===========================================================================
# Cache Configuration
# ===========================================================================


@dataclass
class CacheConfig:
    """Configuration for catalog caching."""
    cache_dir: Path = Path.home() / ".cache" / "rubric"
    enable_caching: bool = True
    cache_format: str = "pickle"  # "pickle" or "json"
    version: str = "1.0.0"
    max_age_days: int = 30
    
    def __post_init__(self):
        """Ensure cache directory exists."""
        if self.enable_caching:
            self.cache_dir.mkdir(parents=True, exist_ok=True)


# ===========================================================================
# Cache Entry
# ===========================================================================


@dataclass
class CacheEntry:
    """A cached catalog entry."""
    version: str
    timestamp: float
    checksum: str
    data: any
    metadata: dict
    
    def is_valid(self, max_age_days: int, expected_version: str) -> bool:
        """Check if cache entry is still valid.
        
        Args:
            max_age_days: Maximum age in days
            expected_version: Expected version string
        
        Returns:
            True if valid
        """
        # Check version
        if self.version != expected_version:
            return False
        
        # Check age
        age_seconds = time.time() - self.timestamp
        age_days = age_seconds / (24 * 3600)
        if age_days > max_age_days:
            return False
        
        return True


# ===========================================================================
# Catalog Cache
# ===========================================================================


class CatalogCache:
    """Catalog caching manager."""
    
    def __init__(self, config: Optional[CacheConfig] = None):
        """Initialize catalog cache.
        
        Args:
            config: Cache configuration
        """
        self.config = config or CacheConfig()
    
    def _get_cache_path(self, key: str) -> Path:
        """Get cache file path for a key.
        
        Args:
            key: Cache key
        
        Returns:
            Path to cache file
        """
        # Hash the key to get a safe filename
        key_hash = hashlib.md5(key.encode()).hexdigest()
        
        if self.config.cache_format == "pickle":
            return self.config.cache_dir / f"{key_hash}.pkl"
        else:
            return self.config.cache_dir / f"{key_hash}.json"
    
    def _compute_checksum(self, data: any) -> str:
        """Compute checksum for data.
        
        Args:
            data: Data to checksum
        
        Returns:
            Checksum string
        """
        # Convert to bytes
        if isinstance(data, bytes):
            data_bytes = data
        elif isinstance(data, str):
            data_bytes = data.encode()
        else:
            # Use pickle for other types
            data_bytes = pickle.dumps(data)
        
        return hashlib.sha256(data_bytes).hexdigest()
    
    def save(
        self,
        key: str,
        data: any,
        metadata: Optional[dict] = None,
    ) -> bool:
        """Save data to cache.
        
        Args:
            key: Cache key
            data: Data to cache
            metadata: Optional metadata
        
        Returns:
            True if saved successfully
        """
        if not self.config.enable_caching:
            return False
        
        try:
            cache_path = self._get_cache_path(key)
            
            # Create cache entry
            entry = CacheEntry(
                version=self.config.version,
                timestamp=time.time(),
                checksum=self._compute_checksum(data),
                data=data,
                metadata=metadata or {},
            )
            
            # Save to disk
            if self.config.cache_format == "pickle":
                with open(cache_path, 'wb') as f:
                    pickle.dump(entry, f)
            else:
                # JSON format (limited to JSON-serializable data)
                with open(cache_path, 'w') as f:
                    json.dump({
                        'version': entry.version,
                        'timestamp': entry.timestamp,
                        'checksum': entry.checksum,
                        'data': entry.data,
                        'metadata': entry.metadata,
                    }, f)
            
            return True
            
        except Exception as e:
            print(f"Warning: Failed to save cache: {e}")
            return False
    
    def load(
        self,
        key: str,
        validate_checksum: bool = True,
    ) -> Optional[any]:
        """Load data from cache.
        
        Args:
            key: Cache key
            validate_checksum: Validate checksum
        
        Returns:
            Cached data or None if not found/invalid
        """
        if not self.config.enable_caching:
            return None
        
        try:
            cache_path = self._get_cache_path(key)
            
            if not cache_path.exists():
                return None
            
            # Load from disk
            if self.config.cache_format == "pickle":
                with open(cache_path, 'rb') as f:
                    entry = pickle.load(f)
            else:
                with open(cache_path, 'r') as f:
                    data = json.load(f)
                    entry = CacheEntry(
                        version=data['version'],
                        timestamp=data['timestamp'],
                        checksum=data['checksum'],
                        data=data['data'],
                        metadata=data['metadata'],
                    )
            
            # Validate
            if not entry.is_valid(self.config.max_age_days, self.config.version):
                return None
            
            # Validate checksum
            if validate_checksum:
                computed_checksum = self._compute_checksum(entry.data)
                if computed_checksum != entry.checksum:
                    print("Warning: Cache checksum mismatch")
                    return None
            
            return entry.data
            
        except Exception as e:
            print(f"Warning: Failed to load cache: {e}")
            return None
    
    def invalidate(self, key: str) -> bool:
        """Invalidate a cache entry.
        
        Args:
            key: Cache key
        
        Returns:
            True if invalidated
        """
        try:
            cache_path = self._get_cache_path(key)
            if cache_path.exists():
                cache_path.unlink()
                return True
            return False
        except Exception as e:
            print(f"Warning: Failed to invalidate cache: {e}")
            return False
    
    def clear_all(self) -> int:
        """Clear all cache entries.
        
        Returns:
            Number of entries cleared
        """
        count = 0
        try:
            for cache_file in self.config.cache_dir.glob("*"):
                if cache_file.is_file():
                    cache_file.unlink()
                    count += 1
        except Exception as e:
            print(f"Warning: Failed to clear cache: {e}")
        
        return count
    
    def get_stats(self) -> dict:
        """Get cache statistics.
        
        Returns:
            Dict with cache stats
        """
        stats = {
            'enabled': self.config.enable_caching,
            'cache_dir': str(self.config.cache_dir),
            'num_entries': 0,
            'total_size_mb': 0.0,
        }
        
        if not self.config.enable_caching:
            return stats
        
        try:
            total_size = 0
            num_entries = 0
            
            for cache_file in self.config.cache_dir.glob("*"):
                if cache_file.is_file():
                    num_entries += 1
                    total_size += cache_file.stat().st_size
            
            stats['num_entries'] = num_entries
            stats['total_size_mb'] = total_size / (1024 * 1024)
            
        except Exception as e:
            print(f"Warning: Failed to get cache stats: {e}")
        
        return stats


# ===========================================================================
# Convenience Functions
# ===========================================================================


_default_cache: Optional[CatalogCache] = None


def get_default_cache() -> CatalogCache:
    """Get the default global cache instance.
    
    Returns:
        CatalogCache instance
    """
    global _default_cache
    if _default_cache is None:
        _default_cache = CatalogCache()
    return _default_cache


def cache_catalog(
    key: str,
    catalog: any,
    metadata: Optional[dict] = None,
) -> bool:
    """Cache a catalog using the default cache.
    
    Args:
        key: Cache key (e.g., catalog path)
        catalog: Catalog to cache
        metadata: Optional metadata
    
    Returns:
        True if cached successfully
    """
    cache = get_default_cache()
    return cache.save(key, catalog, metadata)


def load_cached_catalog(
    key: str,
    validate_checksum: bool = True,
) -> Optional[any]:
    """Load a cached catalog using the default cache.
    
    Args:
        key: Cache key
        validate_checksum: Validate checksum
    
    Returns:
        Cached catalog or None
    """
    cache = get_default_cache()
    return cache.load(key, validate_checksum)


def invalidate_catalog_cache(key: str) -> bool:
    """Invalidate a cached catalog.
    
    Args:
        key: Cache key
    
    Returns:
        True if invalidated
    """
    cache = get_default_cache()
    return cache.invalidate(key)


def clear_catalog_cache() -> int:
    """Clear all cached catalogs.
    
    Returns:
        Number of entries cleared
    """
    cache = get_default_cache()
    return cache.clear_all()

