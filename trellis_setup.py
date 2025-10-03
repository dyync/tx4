import os
import sys
import subprocess
import logging

def setup_trellis_environment():
    """Set up TRELLIS environment variables and paths"""
    
    # Add TRELLIS to Python path
    trellis_path = "/workspace/TRELLIS"
    if trellis_path not in sys.path:
        sys.path.insert(0, trellis_path)
    
    # Set environment variables for optimal performance
    os.environ['SPCONV_ALGO'] = 'native'
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    
    # Verify CUDA availability
    try:
        import torch
        logging.info(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logging.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logging.info(f"CUDA version: {torch.version.cuda}")
    except Exception as e:
        logging.error(f"CUDA check failed: {e}")

def install_trellis_dependencies():
    """Install any missing TRELLIS dependencies"""
    try:
        # Try to import TRELLIS components to check if they're available
        from trellis.pipelines import TrellisImageTo3DPipeline
        logging.info("TRELLIS components imported successfully")
        return True
    except ImportError as e:
        logging.warning(f"TRELLIS import failed: {e}")
        logging.info("Attempting to install missing dependencies...")
        
        try:
            # Install from TRELLIS setup if available
            trellis_path = "/workspace/TRELLIS"
            if os.path.exists(os.path.join(trellis_path, "setup.py")):
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-e", trellis_path])
                logging.info("TRELLIS installed successfully")
                return True
        except Exception as install_error:
            logging.error(f"Failed to install TRELLIS: {install_error}")
            return False
    
    return False

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    setup_trellis_environment()
    install_trellis_dependencies()