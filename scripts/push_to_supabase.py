#!/usr/bin/env python3
"""
Push human trial data back to Supabase.

Used to restore accidentally deleted records.
"""

import json
import os
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client, Client


def load_supabase_credentials(env_path: Path) -> tuple[str, str]:
    """Load Supabase credentials from .env file"""
    load_dotenv(env_path)
    
    url = os.getenv("VITE_PUBLIC_SUPABASE_URL") or os.getenv("SUPABASE_URL")
    key = os.getenv("VITE_PUBLIC_SUPABASE_ANON_KEY") or os.getenv("SUPABASE_ANON_KEY")
    
    if not url or not key:
        raise ValueError(
            "Missing Supabase credentials. "
            "Set VITE_PUBLIC_SUPABASE_URL and VITE_PUBLIC_SUPABASE_ANON_KEY in .env file"
        )
    
    return url, key


def push_participant_data(supabase: Client, participant_file: Path):
    """Push a single participant's data to Supabase"""
    with open(participant_file) as f:
        data = json.load(f)
    
    netid = data["participant_id"]
    
    # Transform back to Supabase format
    supabase_data = {
        "netid": netid,
        "data": {
            "choices": data["choices"],
            "payoffs": data["payoffs"],
            "total_trials": data["total_trials"],
            "final_balance": data["final_balance"],
            "session_completed": data["session_completed"],
            "timestamp": data["timestamp"]
        }
    }
    
    # Add metadata if present
    if "metadata" in data:
        supabase_data["data"].update(data["metadata"])
    
    # Insert into Supabase
    response = supabase.table("scores").insert(supabase_data).execute()
    
    return response


def main():
    """Main entry point"""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent
    
    env_path = project_root / "human-trials" / ".env"
    data_dir = project_root / "analysis" / "data" / "human"
    
    # Participants to restore
    participants = ["Calvin^2", "Calvin^3", "Calvin^4", "Calvin^5"]
    
    print("=" * 60)
    print("Pushing Data to Supabase")
    print("=" * 60)
    
    try:
        # Load credentials
        print("Loading Supabase credentials...")
        url, key = load_supabase_credentials(env_path)
        print("  ✓ Credentials loaded")
        
        # Create Supabase client
        print("Connecting to Supabase...")
        supabase: Client = create_client(url, key)
        print("  ✓ Connected")
        
        # Push each participant
        print(f"\nPushing {len(participants)} participants...")
        for participant_name in participants:
            participant_file = data_dir / f"{participant_name}.json"
            
            if not participant_file.exists():
                print(f"  ✗ {participant_name}: File not found")
                continue
            
            try:
                push_participant_data(supabase, participant_file)
                print(f"  ✓ {participant_name}: Pushed successfully")
            except Exception as e:
                print(f"  ✗ {participant_name}: Error - {e}")
        
        print()
        print("=" * 60)
        print("Complete!")
        print("=" * 60)
        
    except ValueError as e:
        print(f"ERROR: {e}")
    except Exception as e:
        print(f"ERROR: Failed to push data: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

