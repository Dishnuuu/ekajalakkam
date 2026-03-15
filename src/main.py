"""
CivicFix - FastAPI Backend
REST API for grievance management with ML inference.
"""

import json
import os
from datetime import datetime
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

import database
from database import get_db, Complaint


# ============================================================================
# Configuration
# ============================================================================

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "grievance_model.keras")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer_config.json")
ENCODERS_PATH = os.path.join(MODEL_DIR, "label_encoders.json")

# Global variables for ML model
model = None
vectorizer_config = None
label_encoders = None


# ============================================================================
# Pydantic Models (Request/Response Schemas)
# ============================================================================

class ComplaintSubmit(BaseModel):
    """Schema for submitting a new complaint."""
    text: str = Field(..., min_length=10, max_length=2000, 
                      description="Description of the grievance")


class ComplaintResponse(BaseModel):
    """Schema for complaint response."""
    ticket_id: str
    text: str
    department: str
    severity: str
    status: str
    predicted_department: Optional[str]
    predicted_severity: Optional[str]
    created_at: datetime
    
    class Config:
        from_attributes = True


class StatusUpdate(BaseModel):
    """Schema for updating complaint status."""
    status: str = Field(..., description="New status value")


class DashboardStats(BaseModel):
    """Schema for dashboard statistics."""
    total_complaints: int
    by_department: Dict[str, int]
    by_severity: Dict[str, int]
    by_status: Dict[str, int]
    high_severity_count: int
    pending_count: int


class ComplaintList(BaseModel):
    """Schema for list of complaints."""
    complaints: List[ComplaintResponse]
    total: int


# ============================================================================
# ML Model Loading and Inference
# ============================================================================

def load_ml_model() -> None:
    """Load the trained TensorFlow model and configurations."""
    global model, vectorizer_config, label_encoders
    
    print("Loading ML model and configurations...")
    
    # Load model
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Model loaded from: {MODEL_PATH}")
    else:
        print(f"Warning: Model not found at {MODEL_PATH}")
        model = None
    
    # Load vectorizer config
    if os.path.exists(VECTORIZER_PATH):
        with open(VECTORIZER_PATH, 'r', encoding='utf-8') as f:
            vectorizer_config = json.load(f)
        print(f"Vectorizer config loaded from: {VECTORIZER_PATH}")
    else:
        print(f"Warning: Vectorizer config not found at {VECTORIZER_PATH}")
        vectorizer_config = None
    
    # Load label encoders
    if os.path.exists(ENCODERS_PATH):
        with open(ENCODERS_PATH, 'r', encoding='utf-8') as f:
            label_encoders = json.load(f)
        print(f"Label encoders loaded from: {ENCODERS_PATH}")
    else:
        print(f"Warning: Label encoders not found at {ENCODERS_PATH}")
        label_encoders = None
    
    print("ML model loading complete!")


def create_text_vectorizer():
    """Create TextVectorization layer from saved config."""
    if vectorizer_config is None:
        return None
    
    from tensorflow.keras import layers
    
    vectorizer = layers.TextVectorization(
        max_tokens=vectorizer_config['max_tokens'],
        output_mode='int',
        output_sequence_length=vectorizer_config['output_sequence_length'],
        vocabulary=vectorizer_config['vocabulary']
    )
    return vectorizer


def predict_complaint(text: str) -> Dict[str, Any]:
    """
    Run ML inference on complaint text.
    
    Args:
        text: Complaint description
        
    Returns:
        Dictionary with predicted department and severity
    """
    global model, vectorizer_config, label_encoders
    
    # Default fallback values
    default_result = {
        "department": "General",
        "severity": "Low",
        "confidence": 0.0
    }
    
    try:
        if model is None or vectorizer_config is None or label_encoders is None:
            print("ML model not loaded, using default values")
            return default_result
        
        # Create vectorizer
        vectorizer = create_text_vectorizer()
        
        # Preprocess text
        text_array = np.array([text])
        vectorized_text = vectorizer(text_array).numpy()
        
        # Run prediction
        predictions = model.predict(vectorized_text, verbose=0)
        
        # Get department prediction (softmax output)
        dept_probs = predictions[0][0]
        dept_idx = int(np.argmax(dept_probs))
        dept_confidence = float(dept_probs[dept_idx])
        
        # Get severity prediction (sigmoid output)
        severity_prob = float(predictions[1][0][0])
        severity_idx = 1 if severity_prob > 0.5 else 0
        
        # Map indices to labels
        departments = label_encoders.get('department_classes', [])
        severities = label_encoders.get('severity_classes', [])
        
        predicted_department = departments[dept_idx] if dept_idx < len(departments) else "General"
        predicted_severity = severities[severity_idx] if severity_idx < len(severities) else "Low"
        
        return {
            "department": predicted_department,
            "severity": predicted_severity,
            "confidence": dept_confidence,
            "severity_confidence": severity_prob if severity_idx == 1 else 1 - severity_prob
        }
        
    except Exception as e:
        print(f"ML prediction error: {e}")
        return default_result


# ============================================================================
# FastAPI Application
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup
    print("=" * 60)
    print("CivicFix API Starting Up...")
    print("=" * 60)
    
    # Initialize database
    database.init_db()
    
    # Load ML model
    load_ml_model()
    
    yield
    
    # Shutdown
    print("CivicFix API Shutting Down...")


# Create FastAPI app
app = FastAPI(
    title="CivicFix Grievance Redressal API",
    description="API for managing government utility complaints with ML-based categorization",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development; restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "CivicFix API",
        "version": "1.0.0",
        "description": "Government Utility Grievance Redressal System",
        "endpoints": {
            "submit_complaint": "POST /submit_complaint",
            "dashboard_stats": "GET /admin/dashboard",
            "list_complaints": "GET /admin/complaints",
            "update_status": "PUT /admin/update_status/{ticket_id}"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    model_status = "loaded" if model is not None else "not loaded"
    return {
        "status": "healthy",
        "model_status": model_status,
        "timestamp": datetime.utcnow().isoformat()
    }


@app.post("/submit_complaint", response_model=ComplaintResponse)
async def submit_complaint(
    complaint: ComplaintSubmit,
    db: Session = Depends(get_db)
):
    """
    Submit a new complaint.
    
    The ML model automatically categorizes the complaint by department
    and severity based on the text description.
    
    Args:
        complaint: Complaint text
        db: Database session
        
    Returns:
        Created complaint with ticket ID and predictions
    """
    try:
        # Run ML prediction
        prediction = predict_complaint(complaint.text)
        
        # Generate ticket ID
        existing_count = db.query(Complaint).count()
        ticket_id = f"CF-{10000 + existing_count}"
        
        # Create complaint record
        db_complaint = database.create_complaint(
            db=db,
            ticket_id=ticket_id,
            text=complaint.text,
            department=prediction["department"],
            severity=prediction["severity"],
            predicted_department=prediction["department"],
            predicted_severity=prediction["severity"]
        )
        
        return ComplaintResponse(
            ticket_id=db_complaint.ticket_id,
            text=db_complaint.text,
            department=db_complaint.department,
            severity=db_complaint.severity,
            status=db_complaint.status,
            predicted_department=db_complaint.predicted_department,
            predicted_severity=db_complaint.predicted_severity,
            created_at=db_complaint.created_at
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error submitting complaint: {str(e)}"
        )


@app.get("/admin/dashboard", response_model=DashboardStats)
async def get_dashboard_stats(db: Session = Depends(get_db)):
    """
    Get aggregated statistics for admin dashboard.
    
    Returns counts by department, severity, and status.
    
    Args:
        db: Database session
        
    Returns:
        Dashboard statistics
    """
    try:
        stats = database.get_dashboard_stats(db)
        return DashboardStats(**stats)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error fetching dashboard stats: {str(e)}"
        )


@app.get("/admin/complaints", response_model=ComplaintList)
async def get_complaints(
    department: Optional[str] = None,
    status: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """
    Get list of complaints with optional filtering.
    
    Args:
        department: Filter by department (optional)
        status: Filter by status (optional)
        skip: Number of records to skip
        limit: Maximum records to return
        db: Database session
        
    Returns:
        List of complaints with total count
    """
    try:
        query = db.query(Complaint)
        
        if department:
            query = query.filter(Complaint.department == department)
        
        if status:
            query = query.filter(Complaint.status == status)
        
        total = query.count()
        complaints = query.order_by(Complaint.created_at.desc()).offset(skip).limit(limit).all()
        
        return ComplaintList(
            complaints=[ComplaintResponse(
                ticket_id=c.ticket_id,
                text=c.text,
                department=c.department,
                severity=c.severity,
                status=c.status,
                predicted_department=c.predicted_department,
                predicted_severity=c.predicted_severity,
                created_at=c.created_at
            ) for c in complaints],
            total=total
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error fetching complaints: {str(e)}"
        )


@app.get("/admin/complaints/{ticket_id}", response_model=ComplaintResponse)
async def get_complaint(
    ticket_id: str,
    db: Session = Depends(get_db)
):
    """
    Get a specific complaint by ticket ID.
    
    Args:
        ticket_id: Ticket identifier
        db: Database session
        
    Returns:
        Complaint details
    """
    complaint = database.get_complaint_by_ticket_id(db, ticket_id)
    
    if complaint is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Complaint with ticket ID {ticket_id} not found"
        )
    
    return ComplaintResponse(
        ticket_id=complaint.ticket_id,
        text=complaint.text,
        department=complaint.department,
        severity=complaint.severity,
        status=complaint.status,
        predicted_department=complaint.predicted_department,
        predicted_severity=complaint.predicted_severity,
        created_at=complaint.created_at
    )


@app.put("/admin/update_status/{ticket_id}", response_model=ComplaintResponse)
async def update_status(
    ticket_id: str,
    status_update: StatusUpdate,
    db: Session = Depends(get_db)
):
    """
    Update the status of a complaint.
    
    Args:
        ticket_id: Ticket identifier
        status_update: New status value
        db: Database session
        
    Returns:
        Updated complaint details
    """
    valid_statuses = ["Pending", "In Progress", "Resolved", "Closed"]
    
    if status_update.status not in valid_statuses:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid status. Must be one of: {valid_statuses}"
        )
    
    complaint = database.update_complaint_status(db, ticket_id, status_update.status)
    
    if complaint is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Complaint with ticket ID {ticket_id} not found"
        )
    
    return ComplaintResponse(
        ticket_id=complaint.ticket_id,
        text=complaint.text,
        department=complaint.department,
        severity=complaint.severity,
        status=complaint.status,
        predicted_department=complaint.predicted_department,
        predicted_severity=complaint.predicted_severity,
        created_at=complaint.created_at
    )


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
