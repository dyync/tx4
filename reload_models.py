#!/usr/bin/env python3
"""
Preload models for faster startup
"""

import os
import sys
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("preload")

def preload_models():
    """Preload models to cache"""
    try:
        logger.info("🔧 Setting up environment...")
        
        # Add TRELLIS to path
        sys.path.insert(0, '/workspace/TRELLIS')
        
        # Set environment variables
        os.environ['SPCONV_ALGO'] = 'native'
        
        logger.info("✅ Environment setup complete")
        return True
        
    except Exception as e:
        logger.error(f"❌ Preload failed: {e}")
        return False

if __name__ == "__main__":
    preload_models()