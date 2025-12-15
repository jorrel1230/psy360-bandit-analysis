#!/usr/bin/env python3
"""
Clean human trial data by removing participants who played the same machine
for 95% or more of their trials.

Before removing, reports how many data points match this criteria and their names.
"""

import json
from pathlib import Path
from collections import Counter
from typing import List, Dict, Tuple


def analyze_participant(participant_file: Path) -> Tuple[str, bool, float, int]:
    """
    Analyze a participant's data to check if they played the same machine 95%+ of the time.
    
    Returns:
        (participant_id, should_remove, max_frequency, total_trials)
    """
    with open(participant_file) as f:
        data = json.load(f)
    
    participant_id = data["participant_id"]
    choices = data["choices"]
    total_trials = len(choices)
    
    if total_trials == 0:
        return participant_id, False, 0.0, 0
    
    # Count machine usage
    machine_counts = Counter(choices)
    max_count = machine_counts.most_common(1)[0][1]
    max_frequency = max_count / total_trials
    
    # Should remove if 95% or more on same machine
    should_remove = max_frequency >= 0.95
    
    return participant_id, should_remove, max_frequency, total_trials


def clean_human_data(data_dir: Path, dry_run: bool = True) -> List[str]:
    """
    Analyze and optionally remove human participants who played the same machine 95%+ of trials.
    
    Args:
        data_dir: Path to analysis/data/human directory
        dry_run: If True, only report without removing (default: True)
    
    Returns:
        List of participant IDs that should be removed
    """
    human_dir = data_dir / "human"
    
    if not human_dir.exists():
        print(f"ERROR: Human data directory not found: {human_dir}")
        return []
    
    # Find all JSON files
    json_files = list(human_dir.glob("*.json"))
    print(f"Analyzing {len(json_files)} human participants...")
    print()
    
    # Analyze each participant
    to_remove = []
    results = []
    
    for json_file in json_files:
        participant_id, should_remove, max_frequency, total_trials = analyze_participant(json_file)
        
        results.append({
            "participant_id": participant_id,
            "should_remove": should_remove,
            "max_frequency": max_frequency,
            "total_trials": total_trials
        })
        
        if should_remove:
            to_remove.append(participant_id)
    
    # Report findings
    print("=" * 60)
    print("DATA CLEANING REPORT")
    print("=" * 60)
    print(f"Total participants analyzed: {len(json_files)}")
    print(f"Participants to remove (95%+ same machine): {len(to_remove)}")
    print()
    
    if to_remove:
        print("Participants to be removed:")
        print("-" * 60)
        for participant_id in sorted(to_remove):
            # Find details for this participant
            details = next(r for r in results if r["participant_id"] == participant_id)
            print(f"  {participant_id}")
            print(f"    - Max machine frequency: {details['max_frequency']:.1%}")
            print(f"    - Total trials: {details['total_trials']}")
        print("-" * 60)
    else:
        print("No participants need to be removed.")
    
    print()
    
    # Remove files if not dry run
    if not dry_run and to_remove:
        print("Removing files...")
        removed_count = 0
        for participant_id in to_remove:
            file_path = human_dir / f"{participant_id}.json"
            if file_path.exists():
                file_path.unlink()
                removed_count += 1
                print(f"  ✓ Removed: {participant_id}.json")
        
        print()
        print(f"Removed {removed_count} participant data files.")
    elif not dry_run:
        print("No files to remove.")
    else:
        print("DRY RUN: No files were removed. Use --execute to actually remove files.")
    
    return to_remove


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Clean human trial data by removing participants who played the same machine 95%+ of trials"
    )
    
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually remove files (default: dry run, only reports)"
    )
    
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to analysis/data directory (default: script parent/../data)"
    )
    
    args = parser.parse_args()
    
    # Get paths
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent
    
    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = project_root / "analysis" / "data"
    
    print("=" * 60)
    print("Human Data Cleaning")
    print("=" * 60)
    print(f"Data directory: {data_dir}")
    print(f"Mode: {'EXECUTE (will remove files)' if args.execute else 'DRY RUN (report only)'}")
    print()
    
    # Run cleaning
    to_remove = clean_human_data(data_dir, dry_run=not args.execute)
    
    print("=" * 60)
    if args.execute:
        print("Cleaning complete!")
    else:
        print("Analysis complete! Use --execute to remove the files.")
    print("=" * 60)


if __name__ == "__main__":
    main()

