import uvicorn
import redis.asyncio as redis
import time
import sys
import os
from fastapi import FastAPI, Request, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import torch
import logging
import numpy as np
from PIL import Image
import asyncio
import shutil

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

def initialize_trellis():
    """Initialize TRELLIS pipeline"""
    global trellis_pipeline
    try:
        logger.info("Initializing TRELLIS pipeline...")
        
        # Set environment variables for optimal performance
        os.environ['SPCONV_ALGO'] = 'native'
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
        
        # Add TRELLIS to Python path
        sys.path.insert(0, '/workspace/TRELLIS')
        
        # Import TRELLIS components
        from trellis.pipelines import TrellisImageTo3DPipeline
        import imageio
        
        # Load pipeline
        logger.info("Loading TRELLIS model...")
        trellis_pipeline = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
        
        if torch.cuda.is_available():
            trellis_pipeline.cuda()
            logger.info("✅ Pipeline moved to CUDA")
        else:
            logger.warning("⚠️ Running on CPU - performance will be slow")
        
        logger.info("✅ TRELLIS pipeline initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize TRELLIS pipeline: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    global redis_connection
    
    # Initialize Redis (optional)
    try:
        redis_connection = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
        await redis_connection.ping()
        logger.info("✅ Redis connection established")
    except Exception as e:
        logger.warning(f"⚠️ Redis connection failed: {e}")
        redis_connection = None
    
    # Initialize TRELLIS
    if not initialize_trellis():
        logger.error("❌ TRELLIS initialization failed - some endpoints will not work")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    if redis_connection:
        await redis_connection.close()

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "TRELLIS 3D Generation API",
        "status": "running",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "generate_3d": "/generate-3d (POST)",
            "upload_image": "/upload-image (POST)",
            "list_outputs": "/outputs",
            "download": "/download/{filename}"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    pipeline_status = "loaded" if trellis_pipeline is not None else "not loaded"
    gpu_available = torch.cuda.is_available()
    
    health_info = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "pipeline": pipeline_status,
        "gpu_available": gpu_available,
    }
    
    if gpu_available:
        gpu_memory = torch.cuda.get_device_properties(0).total_memory
        health_info["gpu_memory_gb"] = round(gpu_memory / (1024**3), 2)
        health_info["gpu_name"] = torch.cuda.get_device_name(0)
    
    return health_info

@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    """Upload an image for 3D generation"""
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Create uploads directory
        upload_dir = "/workspace/assets/uploads"
        os.makedirs(upload_dir, exist_ok=True)
        
        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"upload_{timestamp}_{file.filename}"
        file_path = os.path.join(upload_dir, filename)
        
        # Save uploaded file
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        logger.info(f"✅ Image uploaded: {filename}")
        
        return {
            "status": "success",
            "filename": filename,
            "file_path": file_path,
            "message": "Image uploaded successfully"
        }
        
    except Exception as e:
        logger.error(f"❌ Image upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/generate-3d")
async def generate_3d(request: Request):
    """Generate 3D assets from image"""
    try:
        data = await request.json()
        logger.info(f"📥 Received generation request: {data}")
        
        # Validate input
        if 'image_path' not in data:
            raise HTTPException(status_code=400, detail="image_path is required")
        
        image_path = data['image_path']
        if not os.path.exists(image_path):
            # Check if it's in assets directory
            assets_path = f"/workspace/assets/{image_path}"
            if os.path.exists(assets_path):
                image_path = assets_path
            else:
                raise HTTPException(status_code=404, detail=f"Image not found: {image_path}")
        
        # Check if TRELLIS is initialized
        if trellis_pipeline is None:
            raise HTTPException(status_code=500, detail="TRELLIS pipeline not initialized")
        
        # Load image
        try:
            image = Image.open(image_path)
            logger.info(f"✅ Loaded image: {image.size}")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")
        
        # Generation parameters
        seed = data.get('seed', 42)
        output_dir = data.get('output_dir', '/workspace/outputs')
        os.makedirs(output_dir, exist_ok=True)
        
        # Start generation
        start_time = time.time()
        logger.info(f"🚀 Starting 3D generation for image: {image_path}")
        
        try:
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
        except Exception as e:
            logger.error(f"❌ TRELLIS generation failed: {e}")
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")
        
        generation_time = time.time() - start_time
        logger.info(f"✅ 3D generation completed in {generation_time:.2f}s")
        
        # Save outputs
        try:
            from trellis.utils import render_utils, postprocessing_utils
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"output_{timestamp}"
            
            # Render videos and save files
            result_files = {}
            
            if 'gaussian' in outputs and len(outputs['gaussian']) > 0:
                video = render_utils.render_video(outputs['gaussian'][0])['color']
                gs_video_path = f"{output_dir}/{base_filename}_gaussian.mp4"
                imageio.mimsave(gs_video_path, video, fps=30)
                result_files['gaussian_video'] = gs_video_path
                logger.info(f"✅ Saved Gaussian video: {gs_video_path}")
            
            if 'radiance_field' in outputs and len(outputs['radiance_field']) > 0:
                video = render_utils.render_video(outputs['radiance_field'][0])['color']
                rf_video_path = f"{output_dir}/{base_filename}_radiance.mp4"
                imageio.mimsave(rf_video_path, video, fps=30)
                result_files['radiance_video'] = rf_video_path
                logger.info(f"✅ Saved radiance field video: {rf_video_path}")
            
            if 'mesh' in outputs and len(outputs['mesh']) > 0:
                video = render_utils.render_video(outputs['mesh'][0])['normal']
                mesh_video_path = f"{output_dir}/{base_filename}_mesh.mp4"
                imageio.mimsave(mesh_video_path, video, fps=30)
                result_files['mesh_video'] = mesh_video_path
                logger.info(f"✅ Saved mesh video: {mesh_video_path}")
                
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
                logger.info(f"✅ Saved GLB: {glb_path}")
                
                # Save PLY file
                ply_path = f"{output_dir}/{base_filename}.ply"
                outputs['gaussian'][0].save_ply(ply_path)
                result_files['ply'] = ply_path
                logger.info(f"✅ Saved PLY: {ply_path}")
            
            return {
                "status": "success",
                "generation_time": f"{generation_time:.2f}s",
                "output_files": result_files,
                "message": "3D generation completed successfully"
            }
            
        except Exception as e:
            logger.error(f"❌ Failed to save outputs: {e}")
            raise HTTPException(status_code=500, detail=f"Output saving failed: {str(e)}")
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error in 3D generation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/outputs")
async def list_outputs():
    """List all generated outputs"""
    try:
        output_dir = "/workspace/outputs"
        if not os.path.exists(output_dir):
            return {"outputs": []}
        
        files = []
        for filename in os.listdir(output_dir):
            file_path = os.path.join(output_dir, filename)
            if os.path.isfile(file_path):
                stat = os.stat(file_path)
                files.append({
                    "name": filename,
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "url": f"/download/{filename}"
                })
        
        return {"outputs": files}
        
    except Exception as e:
        logger.error(f"❌ Error listing outputs: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download generated files"""
    try:
        file_path = f"/workspace/outputs/{filename}"
        if not os.path.exists(file_path):
            raise HTTPException(status_code=404, detail="File not found")
        
        return FileResponse(
            file_path,
            filename=filename,
            media_type='application/octet-stream'
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Download error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Mount static files
app.mount("/outputs", StaticFiles(directory="/workspace/outputs"), name="outputs")
app.mount("/assets", StaticFiles(directory="/workspace/assets"), name="assets")

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=1370,
        log_config=None
    )