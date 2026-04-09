#!/usr/bin/env python3
"""
Rubric CLI wrapper - provides backward compatibility with v1.0 CLI.

This wrapper detects whether the user is using v1.0 or v2.0 syntax
and routes to the appropriate CLI implementation.
"""

import sys
from pathlib import Path


def detect_cli_version(argv):
    """Detect which CLI version is being used.
    
    v2.0 uses subcommands: convert, preview, optimize, catalog, config
    v1.0 uses flat options: --mesh, --catalog, etc.
    
    Returns:
        'v2' if using v2.0 syntax
        'v1' if using v1.0 syntax
    """
    if len(argv) == 0:
        return 'v2'  # Show v2 help by default
    
    # Check for v2 subcommands
    v2_commands = {'convert', 'preview', 'optimize', 'catalog', 'config'}
    if argv[0] in v2_commands:
        return 'v2'
    
    # Check for v1-style options
    v1_options = {'--mesh', '--catalog', '--output', '--studs'}
    if any(arg in v1_options for arg in argv):
        return 'v1'
    
    # Check for flags that suggest v1
    if argv[0].startswith('--'):
        return 'v1'
    
    # If first arg is a file path, assume v1 (old style: rubric model.glb ...)
    if Path(argv[0]).suffix in {'.glb', '.gltf', '.obj'}:
        return 'v1'
    
    # Default to v2
    return 'v2'


def show_migration_tip():
    """Show a tip about migrating to v2.0."""
    print("\n" + "=" * 70)
    print("💡 TIP: You're using the legacy CLI (v1.0)")
    print("   Try the new CLI for a better experience:")
    print("")
    print("   rubric convert model.glb --preset balanced")
    print("")
    print("   See CLI_V2_GUIDE.md for the full guide.")
    print("=" * 70 + "\n")


def main():
    """Main entry point."""
    argv = sys.argv[1:]
    
    # Detect CLI version
    version = detect_cli_version(argv)
    
    if version == 'v2':
        # Use new CLI
        from rubric.cli_v2 import main as cli_v2_main
        return cli_v2_main(argv)
    else:
        # Use legacy CLI
        from rubric.cli import main as cli_v1_main
        result = cli_v1_main(argv)
        
        # Show migration tip (only on success)
        if result == 0:
            show_migration_tip()
        
        return result


if __name__ == '__main__':
    sys.exit(main())

