"""
CivicFix - Database Configuration
SQLAlchemy ORM setup for complaint management.
"""

from datetime import datetime
from typing import Optional, List
from sqlalchemy import create_engine, Column, String, Integer, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session

# Database configuration
DATABASE_URL = "sqlite:///./civicfix.db"

# Create engine with SQLite
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}  # Needed for SQLite
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for ORM models
Base = declarative_base()


class Complaint(Base):
    """
    SQLAlchemy ORM model for storing complaints.
    
    Attributes:
        id: Primary key (auto-increment integer)
        ticket_id: Unique ticket identifier (e.g., CF-10000)
        text: The complaint description
        department: Assigned department (Electricity, Water Supply, etc.)
        severity: Priority level (High or Low)
        status: Current status (Pending, In Progress, Resolved, Closed)
        predicted_department: ML-predicted department
        predicted_severity: ML-predicted severity
        created_at: Timestamp when complaint was created
        updated_at: Timestamp when complaint was last updated
    """
    __tablename__ = "complaints"
    
    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(String(50), unique=True, index=True, nullable=False)
    text = Column(Text, nullable=False)
    department = Column(String(100), nullable=False)
    severity = Column(String(20), nullable=False)
    status = Column(String(50), default="Pending")
    predicted_department = Column(String(100), nullable=True)
    predicted_severity = Column(String(20), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def __repr__(self) -> str:
        return f"<Complaint(ticket_id='{self.ticket_id}', department='{self.department}', severity='{self.severity}')>"


def create_tables() -> None:
    """Create all database tables."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Session:
    """
    Dependency to get database session.
    
    Yields:
        Database session object
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Initialize database by creating tables."""
    create_tables()
    print("Database initialized successfully!")


# Utility functions for complaint operations
def create_complaint(
    db: Session,
    ticket_id: str,
    text: str,
    department: str,
    severity: str,
    predicted_department: Optional[str] = None,
    predicted_severity: Optional[str] = None
) -> Complaint:
    """
    Create a new complaint record.
    
    Args:
        db: Database session
        ticket_id: Unique ticket identifier
        text: Complaint description
        department: Assigned department
        severity: Priority level
        predicted_department: ML-predicted department
        predicted_severity: ML-predicted severity
        
    Returns:
        Created complaint object
    """
    db_complaint = Complaint(
        ticket_id=ticket_id,
        text=text,
        department=department,
        severity=severity,
        predicted_department=predicted_department or department,
        predicted_severity=predicted_severity or severity
    )
    db.add(db_complaint)
    db.commit()
    db.refresh(db_complaint)
    return db_complaint


def get_complaint_by_ticket_id(db: Session, ticket_id: str) -> Optional[Complaint]:
    """
    Get complaint by ticket ID.
    
    Args:
        db: Database session
        ticket_id: Ticket identifier
        
    Returns:
        Complaint object or None if not found
    """
    return db.query(Complaint).filter(Complaint.ticket_id == ticket_id).first()


def get_all_complaints(db: Session, skip: int = 0, limit: int = 100) -> List[Complaint]:
    """
    Get all complaints with pagination.
    
    Args:
        db: Database session
        skip: Number of records to skip
        limit: Maximum number of records to return
        
    Returns:
        List of complaint objects
    """
    return db.query(Complaint).offset(skip).limit(limit).all()


def get_complaints_by_department(db: Session, department: str) -> List[Complaint]:
    """
    Get complaints filtered by department.
    
    Args:
        db: Database session
        department: Department name to filter by
        
    Returns:
        List of complaint objects
    """
    return db.query(Complaint).filter(Complaint.department == department).all()


def update_complaint_status(db: Session, ticket_id: str, new_status: str) -> Optional[Complaint]:
    """
    Update complaint status.
    
    Args:
        db: Database session
        ticket_id: Ticket identifier
        new_status: New status value
        
    Returns:
        Updated complaint object or None if not found
    """
    db_complaint = get_complaint_by_ticket_id(db, ticket_id)
    if db_complaint:
        db_complaint.status = new_status
        db_complaint.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(db_complaint)
    return db_complaint


def get_dashboard_stats(db: Session) -> dict:
    """
    Get aggregated statistics for admin dashboard.
    
    Args:
        db: Database session
        
    Returns:
        Dictionary containing dashboard statistics
    """
    total_complaints = db.query(Complaint).count()
    
    # Count by department
    dept_counts = db.query(
        Complaint.department,
        db.query(Complaint).filter(Complaint.department == Complaint.department).count()
    ).group_by(Complaint.department).all()
    
    # Simplified approach for department counts
    departments = db.query(Complaint.department).distinct().all()
    by_department = {}
    for dept in departments:
        count = db.query(Complaint).filter(Complaint.department == dept[0]).count()
        by_department[dept[0]] = count
    
    # Count by severity
    high_severity = db.query(Complaint).filter(Complaint.severity == "High").count()
    low_severity = db.query(Complaint).filter(Complaint.severity == "Low").count()
    
    # Count by status
    pending = db.query(Complaint).filter(Complaint.status == "Pending").count()
    in_progress = db.query(Complaint).filter(Complaint.status == "In Progress").count()
    resolved = db.query(Complaint).filter(Complaint.status == "Resolved").count()
    closed = db.query(Complaint).filter(Complaint.status == "Closed").count()
    
    return {
        "total_complaints": total_complaints,
        "by_department": by_department,
        "by_severity": {
            "High": high_severity,
            "Low": low_severity
        },
        "by_status": {
            "Pending": pending,
            "In Progress": in_progress,
            "Resolved": resolved,
            "Closed": closed
        },
        "high_severity_count": high_severity,
        "pending_count": pending
    }
