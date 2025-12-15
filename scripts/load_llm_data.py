#!/usr/bin/env python3
"""
Load and copy LLM trial data from llm-trials/data/ to analysis/data/llm/

Validates data against schema and preserves directory structure.
"""

import json
import shutil
from pathlib import Path
from typing import List, Dict, Any


def validate_data_file(file_path: Path, schema_path: Path) -> bool:
    """Validate a data file against the schema (basic validation)"""
    try:
        with open(file_path) as f:
            data = json.load(f)
        
        # Check required fields
        required_fields = [
            "participant_id", "participant_type", "choices", "payoffs",
            "total_trials", "final_balance", "session_completed", "timestamp"
        ]
        
        for field in required_fields:
            if field not in data:
                print(f"  WARNING: Missing required field '{field}' in {file_path.name}")
                return False
        
        # Check participant_type
        if data["participant_type"] != "llm":
            print(f"  WARNING: Expected participant_type='llm', got '{data['participant_type']}'")
            return False
        
        # Check array lengths match
        if len(data["choices"]) != data["total_trials"]:
            print(f"  WARNING: choices length ({len(data['choices'])}) != total_trials ({data['total_trials']})")
            return False
        
        if len(data["payoffs"]) != data["total_trials"]:
            print(f"  WARNING: payoffs length ({len(data['payoffs'])}) != total_trials ({data['total_trials']})")
            return False
        
        return True
    except json.JSONDecodeError as e:
        print(f"  ERROR: Invalid JSON in {file_path.name}: {e}")
        return False
    except Exception as e:
        print(f"  ERROR: Failed to validate {file_path.name}: {e}")
        return False


def load_llm_data(source_dir: Path, dest_dir: Path, schema_path: Path) -> List[Dict[str, Any]]:
    """
    Copy all LLM data files from source to destination, preserving structure.
    
    Args:
        source_dir: Path to llm-trials/data/
        dest_dir: Path to analysis/data/llm/
        schema_path: Path to schema file (for reference)
    
    Returns:
        List of metadata dicts for each loaded file
    """
    source_dir = Path(source_dir)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    loaded_files = []
    
    # Find all condition directories
    for condition_dir in source_dir.iterdir():
        if not condition_dir.is_dir():
            continue
        
        condition = condition_dir.name
        
        # Only process neutral condition
        if condition != "neutral":
            continue
        
        print(f"Processing condition: {condition}")
        
        # Create destination directory for this condition
        condition_dest = dest_dir / condition
        condition_dest.mkdir(parents=True, exist_ok=True)
        
        # Find all JSON files in this condition
        json_files = list(condition_dir.glob("*.json"))
        print(f"  Found {len(json_files)} JSON files")
        
        for json_file in json_files:
            # Validate
            if not validate_data_file(json_file, schema_path):
                print(f"  SKIPPING: {json_file.name} (validation failed)")
                continue
            
            # Load data to extract metadata
            with open(json_file) as f:
                data = json.load(f)
            
            # Copy file
            dest_file = condition_dest / json_file.name
            shutil.copy2(json_file, dest_file)
            
            # Extract metadata
            metadata = {
                "participant_id": data["participant_id"],
                "model_name": data.get("model_name"),
                "condition": data.get("metadata", {}).get("experimental_condition", condition),
                "temperature": data.get("metadata", {}).get("temperature"),
                "choices": data["choices"],
                "payoffs": data["payoffs"],
                "total_trials": data["total_trials"],
                "file_path": str(dest_file.relative_to(dest_dir.parent.parent))
            }
            
            loaded_files.append(metadata)
            print(f"  ✓ Loaded: {json_file.name}")
    
    return loaded_files


def main():
    """Main entry point"""
    # Get paths relative to script location
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent
    
    source_dir = project_root / "llm-trials" / "data"
    dest_dir = project_root / "analysis" / "data" / "llm"
    schema_path = project_root / "shared" / "data-schemas" / "trial-data.schema.json"
    
    if not source_dir.exists():
        print(f"ERROR: Source directory not found: {source_dir}")
        return
    
    print("=" * 60)
    print("Loading LLM Data")
    print("=" * 60)
    print(f"Source: {source_dir}")
    print(f"Destination: {dest_dir}")
    print()
    
    loaded_files = load_llm_data(source_dir, dest_dir, schema_path)
    
    print()
    print("=" * 60)
    print(f"Summary: Loaded {len(loaded_files)} valid LLM data files")
    print("=" * 60)


if __name__ == "__main__":
    main()

