#!/usr/bin/env python3
"""
Load human trial data from Supabase and save to analysis/data/human/

Reads Supabase credentials from human-trials/.env file.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any
from dotenv import load_dotenv
from supabase import create_client, Client


def load_supabase_credentials(env_path: Path) -> tuple[str, str]:
    """Load Supabase credentials from .env file"""
    load_dotenv(env_path)
    
    # Note: Vite uses VITE_PUBLIC_ prefix, but we need the actual env vars
    # The .env file should have these without the prefix for Python
    url = os.getenv("VITE_PUBLIC_SUPABASE_URL") or os.getenv("SUPABASE_URL")
    key = os.getenv("VITE_PUBLIC_SUPABASE_ANON_KEY") or os.getenv("SUPABASE_ANON_KEY")
    
    if not url or not key:
        raise ValueError(
            "Missing Supabase credentials. "
            "Set VITE_PUBLIC_SUPABASE_URL and VITE_PUBLIC_SUPABASE_ANON_KEY in .env file"
        )
    
    return url, key


def fetch_human_data(supabase: Client) -> List[Dict[str, Any]]:
    """
    Fetch all completed human trial data from Supabase.
    
    Returns:
        List of participant data dicts
    """
    # Query for completed sessions
    response = supabase.table("scores").select("netid, data").execute()
    
    participants = []
    
    for row in response.data:
        netid = row["netid"]
        data = row.get("data", {})
        
        # Check if session was completed
        if not data.get("session_completed", False):
            continue
        
        # Extract required fields
        choices = data.get("choices", [])
        payoffs_revenue = data.get("payoffs", [])  # Human data stores revenue
        
        # Machine costs (from machine-config.json)
        machine_costs = {1: 20, 2: 18, 3: 15, 4: 25, 5: 20, 6: 25}
        
        # Convert revenue to profit (net gain) by subtracting machine cost
        payoffs_profit = []
        for i, choice in enumerate(choices):
            if i < len(payoffs_revenue) and 1 <= choice <= 6:
                revenue = payoffs_revenue[i]
                cost = machine_costs[choice]
                profit = revenue - cost
                payoffs_profit.append(round(profit, 2))
            else:
                payoffs_profit.append(0.0)
        
        participant_data = {
            "participant_id": netid,
            "participant_type": "human",
            "choices": choices,
            "payoffs": payoffs_profit,  # Now normalized to profit
            "total_trials": data.get("total_trials", 0),
            "final_balance": data.get("final_balance", 0),
            "session_completed": data.get("session_completed", False),
            "timestamp": data.get("timestamp", ""),
            "metadata": {
                "user_agent": data.get("user_agent"),
                "screen_resolution": data.get("screen_resolution")
            }
        }
        
        # Validate
        if len(participant_data["choices"]) != participant_data["total_trials"]:
            print(f"  WARNING: {netid} - choices length mismatch")
            continue
        
        if len(participant_data["payoffs"]) != participant_data["total_trials"]:
            print(f"  WARNING: {netid} - payoffs length mismatch")
            continue
        
        participants.append(participant_data)
    
    return participants


def save_human_data(participants: List[Dict[str, Any]], dest_dir: Path):
    """Save human data to JSON files"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    for participant in participants:
        participant_id = participant["participant_id"]
        file_path = dest_dir / f"{participant_id}.json"
        
        with open(file_path, 'w') as f:
            json.dump(participant, f, indent=2)
        
        print(f"  ✓ Saved: {participant_id}.json")


def main():
    """Main entry point"""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent
    
    env_path = project_root / "human-trials" / ".env"
    dest_dir = project_root / "analysis" / "data" / "human"
    
    print("=" * 60)
    print("Loading Human Data from Supabase")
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
        
        # Fetch data
        print("Fetching human trial data...")
        participants = fetch_human_data(supabase)
        print(f"  Found {len(participants)} completed sessions")
        
        # Save data
        print("Saving data files...")
        save_human_data(participants, dest_dir)
        
        print()
        print("=" * 60)
        print(f"Summary: Loaded {len(participants)} human data files")
        print("=" * 60)
        
    except ValueError as e:
        print(f"ERROR: {e}")
    except Exception as e:
        print(f"ERROR: Failed to load human data: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

