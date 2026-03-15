"""
CivicFix - Streamlit Frontend
Citizen Portal and Admin Dashboard for grievance management.
"""

import requests
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ============================================================================
# Configuration
# ============================================================================

API_BASE_URL = "http://localhost:8000"
ADMIN_PASSWORD = "admin123"

st.set_page_config(
    page_title="CivicFix - Grievance Redressal System",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# Helper Functions
# ============================================================================

def check_api_health() -> bool:
    """Check if the API is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def submit_complaint(text: str) -> dict:
    """Submit a new complaint via API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/submit_complaint",
            json={"text": text},
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.json().get("detail", "Unknown error")}
    except requests.exceptions.RequestException as e:
        return {"error": f"Connection error: {str(e)}"}


def get_dashboard_stats() -> dict:
    """Get dashboard statistics from API."""
    try:
        response = requests.get(f"{API_BASE_URL}/admin/dashboard", timeout=10)
        if response.status_code == 200:
            return response.json()
        return {}
    except requests.exceptions.RequestException:
        return {}


def get_complaints(department: str = None, status: str = None) -> dict:
    """Get complaints list from API."""
    try:
        params = {}
        if department:
            params["department"] = department
        if status:
            params["status"] = status
        
        response = requests.get(
            f"{API_BASE_URL}/admin/complaints",
            params=params,
            timeout=10
        )
        if response.status_code == 200:
            return response.json()
        return {"complaints": [], "total": 0}
    except requests.exceptions.RequestException:
        return {"complaints": [], "total": 0}


def update_complaint_status(ticket_id: str, new_status: str) -> dict:
    """Update complaint status via API."""
    try:
        response = requests.put(
            f"{API_BASE_URL}/admin/update_status/{ticket_id}",
            json={"status": new_status},
            timeout=10
        )
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": response.json().get("detail", "Unknown error")}
    except requests.exceptions.RequestException as e:
        return {"error": f"Connection error: {str(e)}"}


# ============================================================================
# CSS Styling
# ============================================================================

st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .kpi-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .kpi-value {
        font-size: 2.5rem;
        font-weight: bold;
    }
    .kpi-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        color: #155724;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 5px;
        padding: 1rem;
        color: #721c24;
    }
    </style>
""", unsafe_allow_html=True)


# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main application entry point."""
    
    # Header
    st.markdown('<p class="main-header">🏛️ CivicFix</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Government Utility Grievance Redressal System</p>', unsafe_allow_html=True)
    
    # Check API health
    api_healthy = check_api_health()
    if not api_healthy:
        st.warning("⚠️ Backend API is not running. Please start the FastAPI server on port 8000.")
    
    # Sidebar navigation
    st.sidebar.title("🧭 Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["📝 Citizen Portal", "👤 Admin Dashboard"],
        index=0
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info("""
    **CivicFix** enables citizens to report utility grievances and helps government administrators track and resolve them efficiently using AI-powered categorization.
    
    **Departments:**
    - Electricity
    - Water Supply
    - Waste-Water/Sewage
    - Billing & Accounts
    """)
    
    # Route to appropriate page
    if page == "📝 Citizen Portal":
        citizen_portal()
    else:
        admin_dashboard()


def citizen_portal():
    """Citizen Portal for submitting complaints."""
    st.header("📝 Submit Your Grievance")
    st.markdown("Report issues related to government utilities. Our AI system will automatically categorize and route your complaint.")

    # Check API health
    api_healthy = check_api_health()
    
    if not api_healthy:
        st.error("⚠️ Backend API is not running. Please start the FastAPI server on port 8000.")
        return

    # Complaint form
    with st.form(key="complaint_form", clear_on_submit=True):
        st.subheader("Describe Your Issue")

        complaint_text = st.text_area(
            label="What's the problem?",
            placeholder="E.g., 'No water supply in our area for 2 days' or 'Electricity pole sparking dangerously'",
            help="Please provide as much detail as possible including location and duration of the issue",
            height=150
        )

        submit_button = st.form_submit_button(
            label="📤 Submit Complaint",
            use_container_width=True
        )

        if submit_button:
            if len(complaint_text.strip()) < 10:
                st.error("Please provide a more detailed description (at least 10 characters)")
            else:
                with st.spinner("Processing your complaint..."):
                    result = submit_complaint(complaint_text)

                if "error" in result:
                    st.error(f"❌ Error: {result['error']}")
                else:
                    st.success("""
                        ### ✅ Ticket Registered Successfully!

                        Your grievance has been submitted and will be addressed soon.
                    """)

                    # Display ticket details
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("Ticket ID", result.get("ticket_id", "N/A"))

                    with col2:
                        dept_emoji = get_department_emoji(result.get("department", ""))
                        st.metric("Department", f"{dept_emoji} {result.get('department', 'N/A')}")

                    with col3:
                        severity_emoji = "🔴" if result.get("severity") == "High" else "🟢"
                        st.metric("Priority", f"{severity_emoji} {result.get('severity', 'N/A')}")

                    st.info(f"""
                    **Predicted Category:** The AI system has categorized your complaint as:
                    - **Department:** {result.get('predicted_department', 'N/A')}
                    - **Severity:** {result.get('predicted_severity', 'N/A')}

                    You can reference your complaint using the Ticket ID above.
                    """)


def admin_dashboard():
    """Admin Dashboard for viewing and managing complaints."""
    st.header("👤 Admin Dashboard")
    
    # Login check
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    
    if not st.session_state.logged_in:
        login_page()
    else:
        dashboard_content()


def login_page():
    """Admin login page."""
    st.markdown("### 🔐 Admin Login Required")
    
    password = st.text_input(
        label="Enter Admin Password",
        type="password",
        help="Default password: admin123"
    )
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Login", use_container_width=True):
            if password == ADMIN_PASSWORD:
                st.session_state.logged_in = True
                st.success("Login successful! Redirecting...")
                st.rerun()
            else:
                st.error("Invalid password. Please try again.")


def dashboard_content():
    """Main dashboard content for logged-in admins."""
    # Logout button in sidebar
    st.sidebar.button("🚪 Logout", on_click=logout, use_container_width=True)

    # Check API health
    api_healthy = check_api_health()
    
    if not api_healthy:
        st.error("⚠️ Cannot connect to backend API. Please ensure the server is running.")
        return

    # Fetch dashboard stats
    stats = get_dashboard_stats()
    
    if not stats:
        st.warning("Unable to fetch dashboard statistics.")
        return
    
    # KPI Cards
    st.subheader("📊 Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="kpi-card" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);">
            <div class="kpi-value">{stats.get('total_complaints', 0)}</div>
            <div class="kpi-label">Total Complaints</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="kpi-card" style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);">
            <div class="kpi-value">{stats.get('high_severity_count', 0)}</div>
            <div class="kpi-label">High Priority</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="kpi-card" style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);">
            <div class="kpi-value">{stats.get('pending_count', 0)}</div>
            <div class="kpi-label">Pending</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        resolved = stats.get('by_status', {}).get('Resolved', 0)
        closed = stats.get('by_status', {}).get('Closed', 0)
        st.markdown(f"""
        <div class="kpi-card" style="background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);">
            <div class="kpi-value">{resolved + closed}</div>
            <div class="kpi-label">Resolved/Closed</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Charts Row
    st.subheader("📈 Analytics")
    col1, col2 = st.columns(2)
    
    with col1:
        # Department Distribution (Bar Chart)
        by_dept = stats.get('by_department', {})
        if by_dept:
            df_dept = pd.DataFrame({
                'Department': list(by_dept.keys()),
                'Count': list(by_dept.values())
            })
            
            fig_dept = px.bar(
                df_dept,
                x='Department',
                y='Count',
                title='Complaints by Department',
                color='Count',
                color_continuous_scale='Blues'
            )
            fig_dept.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_dept, use_container_width=True)
    
    with col2:
        # Severity Distribution (Pie Chart)
        by_severity = stats.get('by_severity', {})
        if by_severity:
            df_sev = pd.DataFrame({
                'Severity': list(by_severity.keys()),
                'Count': list(by_severity.values())
            })
            
            fig_sev = px.pie(
                df_sev,
                names='Severity',
                values='Count',
                title='Complaints by Severity',
                color='Severity',
                color_discrete_map={'High': '#f5576c', 'Low': '#43e97b'}
            )
            fig_sev.update_layout(height=400)
            st.plotly_chart(fig_sev, use_container_width=True)
    
    st.markdown("---")
    
    # Status Distribution
    st.subheader("📋 Status Distribution")
    by_status = stats.get('by_status', {})
    if by_status:
        df_status = pd.DataFrame({
            'Status': list(by_status.keys()),
            'Count': list(by_status.values())
        })
        
        fig_status = px.bar(
            df_status,
            x='Status',
            y='Count',
            title='Complaints by Status',
            color='Status',
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig_status.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig_status, use_container_width=True)
    
    st.markdown("---")
    
    # Complaints Table with Actions
    st.subheader("📋 Complaint Management")
    
    # Filters
    col1, col2 = st.columns(2)
    with col1:
        dept_filter = st.selectbox(
            "Filter by Department",
            ["All"] + list(stats.get('by_department', {}).keys())
        )
    with col2:
        status_filter = st.selectbox(
            "Filter by Status",
            ["All", "Pending", "In Progress", "Resolved", "Closed"]
        )
    
    # Fetch complaints
    dept_param = None if dept_filter == "All" else dept_filter
    status_param = None if status_filter == "All" else status_filter
    
    complaints_data = get_complaints(department=dept_param, status=status_param)
    complaints = complaints_data.get('complaints', [])
    
    if complaints:
        # Create DataFrame
        df_complaints = pd.DataFrame(complaints)
        df_complaints['created_at'] = pd.to_datetime(df_complaints['created_at']).dt.strftime('%Y-%m-%d %H:%M')
        
        # Display table
        st.dataframe(
            df_complaints[['ticket_id', 'text', 'department', 'severity', 'status', 'created_at']],
            use_container_width=True,
            height=400
        )
        
        # Action section
        st.markdown("### 🔧 Update Status")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            ticket_to_update = st.selectbox(
                "Select Ticket",
                options=[c['ticket_id'] for c in complaints],
                format_func=lambda x: f"{x}"
            )
        with col2:
            new_status = st.selectbox(
                "New Status",
                options=["Pending", "In Progress", "Resolved", "Closed"]
            )
        with col3:
            if st.button("Update Status", use_container_width=True):
                result = update_complaint_status(ticket_to_update, new_status)
                if "error" in result:
                    st.error(f"Error: {result['error']}")
                else:
                    st.success(f"✅ Ticket {ticket_to_update} updated to '{new_status}'")
                    st.rerun()
    else:
        st.info("No complaints found matching the selected filters.")


def logout():
    """Handle admin logout."""
    st.session_state.logged_in = False
    st.rerun()


def get_department_emoji(department: str) -> str:
    """Get emoji for department."""
    emojis = {
        "Electricity": "⚡",
        "Water Supply": "💧",
        "Waste-Water/Sewage": "🚽",
        "Billing & Accounts": "📄",
        "General": "📋"
    }
    return emojis.get(department, "📋")


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    main()
