import uvicorn
import redis.asyncio as redis
import time
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import os
import torch
import logging
import numpy as np
from PIL import Image
import asyncio

# Configure logging
LOG_PATH = '/workspace/logs'
os.makedirs(LOG_PATH, exist_ok=True)
LOGFILE = f'{LOG_PATH}/trellis_server.log'

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s - %(name)s - %(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(LOGFILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("trellis-server")

# Initialize FastAPI app
app = FastAPI(title="TRELLIS 3D Generation API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
trellis_pipeline = None
redis_connection = None

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    global redis_connection
    try:
        redis_connection = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
        await redis_connection.ping()
        logger.info("Redis connection established")
    except Exception as e:
        logger.warning(f"Redis connection failed: {e}")
        redis_connection = None

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    if redis_connection:
        await redis_connection.close()

def initialize_trellis():
    """Initialize TRELLIS pipeline"""
    global trellis_pipeline
    try:
        logger.info("Initializing TRELLIS pipeline...")
        
        # Set environment variables for optimal performance
        os.environ['SPCONV_ALGO'] = 'native'
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
        
        # Import TRELLIS components
        from trellis.pipelines import TrellisImageTo3DPipeline
        import imageio
        
        # Load pipeline
        trellis_pipeline = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
        trellis_pipeline.cuda()
        
        logger.info("TRELLIS pipeline initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize TRELLIS pipeline: {e}")
        return False

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "TRELLIS 3D Generation API",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "generate_3d": "/generate-3d (POST)",
            "get_result": "/result/{job_id}",
            "download": "/download/{filename}"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    pipeline_status = "loaded" if trellis_pipeline is not None else "not loaded"
    gpu_available = torch.cuda.is_available()
    gpu_memory = torch.cuda.get_device_properties(0).total_memory if gpu_available else 0
    
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "pipeline": pipeline_status,
        "gpu_available": gpu_available,
        "gpu_memory_gb": round(gpu_memory / (1024**3), 2) if gpu_available else 0
    }

@app.post("/generate-3d")
async def generate_3d(request: Request):
    """Generate 3D assets from image"""
    try:
        data = await request.json()
        logger.info(f"Received generation request: {data}")
        
        # Validate input
        if 'image_path' not in data:
            raise HTTPException(status_code=400, detail="image_path is required")
        
        image_path = data['image_path']
        if not os.path.exists(image_path):
            raise HTTPException(status_code=404, detail=f"Image not found: {image_path}")
        
        # Initialize pipeline if not already done
        if trellis_pipeline is None:
            if not initialize_trellis():
                raise HTTPException(status_code=500, detail="Failed to initialize TRELLIS pipeline")
        
        # Load image
        image = Image.open(image_path)
        
        # Generation parameters
        seed = data.get('seed', 42)
        output_dir = data.get('output_dir', '/workspace/outputs')
        os.makedirs(output_dir, exist_ok=True)
        
        # Start generation
        start_time = time.time()
        logger.info(f"Starting 3D generation for image: {image_path}")
        
        outputs = trellis_pipeline.run(
            image,
            seed=seed,
            sparse_structure_sampler_params=data.get('sparse_structure_sampler_params', {
                "steps": 12,
                "cfg_strength": 7.5,
            }),
            slat_sampler_params=data.get('slat_sampler_params', {
                "steps": 12,
                "cfg_strength": 3,
            }),
        )
        
        generation_time = time.time() - start_time
        logger.info(f"3D generation completed in {generation_time:.2f}s")
        
        # Save outputs
        from trellis.utils import render_utils, postprocessing_utils
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_filename = f"output_{timestamp}"
        
        # Render videos
        result_files = {}
        
        if 'gaussian' in outputs and len(outputs['gaussian']) > 0:
            video = render_utils.render_video(outputs['gaussian'][0])['color']
            gs_video_path = f"{output_dir}/{base_filename}_gaussian.mp4"
            imageio.mimsave(gs_video_path, video, fps=30)
            result_files['gaussian_video'] = gs_video_path
        
        if 'radiance_field' in outputs and len(outputs['radiance_field']) > 0:
            video = render_utils.render_video(outputs['radiance_field'][0])['color']
            rf_video_path = f"{output_dir}/{base_filename}_radiance.mp4"
            imageio.mimsave(rf_video_path, video, fps=30)
            result_files['radiance_video'] = rf_video_path
        
        if 'mesh' in outputs and len(outputs['mesh']) > 0:
            video = render_utils.render_video(outputs['mesh'][0])['normal']
            mesh_video_path = f"{output_dir}/{base_filename}_mesh.mp4"
            imageio.mimsave(mesh_video_path, video, fps=30)
            result_files['mesh_video'] = mesh_video_path
            
            # Save GLB file
            glb = postprocessing_utils.to_glb(
                outputs['gaussian'][0],
                outputs['mesh'][0],
                simplify=data.get('simplify', 0.95),
                texture_size=data.get('texture_size', 1024),
            )
            glb_path = f"{output_dir}/{base_filename}.glb"
            glb.export(glb_path)
            result_files['glb'] = glb_path
            
            # Save PLY file
            ply_path = f"{output_dir}/{base_filename}.ply"
            outputs['gaussian'][0].save_ply(ply_path)
            result_files['ply'] = ply_path
        
        return {
            "status": "success",
            "generation_time": f"{generation_time:.2f}s",
            "output_files": result_files,
            "message": "3D generation completed successfully"
        }
        
    except Exception as e:
        logger.error(f"Error in 3D generation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/result/{job_id}")
async def get_result(job_id: str):
    """Get result for a specific job"""
    # Implementation for async job tracking
    return {"job_id": job_id, "status": "completed"}

@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download generated files"""
    file_path = f"/workspace/outputs/{filename}"
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(file_path, filename=filename)

# Mount static files
app.mount("/outputs", StaticFiles(directory="/workspace/outputs"), name="outputs")
app.mount("/videos", StaticFiles(directory="/workspace/videos"), name="videos")

if __name__ == "__main__":
    # Initialize TRELLIS on startup
    initialize_trellis()
    
    # Start server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=1370,
        log_config=None
    )