#!/usr/bin/env python3
import sys
import traceback

try:
    print("Starting app import...")
    import app
    print("✓ App imported successfully!")
except Exception as e:
    print(f"✗ Error importing app: {e}")
    traceback.print_exc()
