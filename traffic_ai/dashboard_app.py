"""
Streamlit Dashboard for Traffic Congestion Management System
Real-time visualization of signal states, vehicle counts, and congestion
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
import json
from typing import Dict
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main_controller import TrafficController


# Page configuration
st.set_page_config(
    page_title="Chennai Traffic Management",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .junction-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .signal-green {
        color: #00ff00;
        font-weight: bold;
    }
    .signal-red {
        color: #ff0000;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


class TrafficDashboard:
    """Streamlit dashboard for traffic management system."""
    
    def __init__(self):
        """Initialize dashboard."""
        self.controller = None
        self.historical_data = []
    
    def initialize_controller(self):
        """Initialize traffic controller."""
        if self.controller is None:
            self.controller = TrafficController(update_interval=10)
            self.controller.start()
    
    def render_header(self):
        """Render dashboard header."""
        st.markdown('<div class="main-header">🚦 Chennai Traffic Congestion Management System</div>', 
                   unsafe_allow_html=True)
        st.markdown("---")
    
    def render_junction_status(self, junction_name: str, status: Dict):
        """Render status card for a junction."""
        junction_data = status['junctions'].get(junction_name, {})
        traffic_data = junction_data.get('traffic', {})
        signal_a = junction_data.get('signal_a', {})
        signal_b = junction_data.get('signal_b', {})
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.subheader(f"📍 {junction_name}")
        
        with col2:
            vehicle_count = traffic_data.get('vehicle_count', 0)
            congestion = traffic_data.get('congestion_level', 'Medium')
            ambulance = traffic_data.get('ambulance_detected', False)
            
            st.metric("Vehicles", vehicle_count)
            st.write(f"Congestion: **{congestion}**")
            if ambulance:
                st.write("🚑 **AMBULANCE DETECTED**")
        
        with col3:
            signal_a_state = signal_a.get('state', 'red')
            signal_a_remaining = signal_a.get('remaining', 0)
            signal_a_color = "🟢" if signal_a_state == 'green' else "🔴"
            st.write(f"**Signal A:** {signal_a_color} {signal_a_state.upper()}")
            st.write(f"Remaining: {signal_a_remaining}s")
        
        with col4:
            signal_b_state = signal_b.get('state', 'red')
            signal_b_remaining = signal_b.get('remaining', 0)
            signal_b_color = "🟢" if signal_b_state == 'green' else "🔴"
            st.write(f"**Signal B:** {signal_b_color} {signal_b_state.upper()}")
            st.write(f"Remaining: {signal_b_remaining}s")
        
        st.markdown("---")
    
    def render_congestion_heatmap(self, status: Dict):
        """Render congestion heatmap for all junctions."""
        st.subheader("📊 City-Wide Congestion Heatmap")
        
        junctions = []
        congestion_levels = []
        vehicle_counts = []
        
        for junction_name, junction_data in status['junctions'].items():
            junctions.append(junction_name)
            traffic = junction_data.get('traffic', {})
            congestion = traffic.get('congestion_level', 'Medium')
            vehicle_count = traffic.get('vehicle_count', 0)
            
            congestion_levels.append(congestion)
            vehicle_counts.append(vehicle_count)
        
        # Create heatmap data
        df = pd.DataFrame({
            'Junction': junctions,
            'Congestion Level': congestion_levels,
            'Vehicle Count': vehicle_counts
        })
        
        # Map congestion to numeric values
        congestion_map = {'Low': 1, 'Medium': 2, 'High': 3}
        df['Congestion Value'] = df['Congestion Level'].map(congestion_map)
        
        # Create heatmap
        fig = px.bar(
            df,
            x='Junction',
            y='Vehicle Count',
            color='Congestion Value',
            color_continuous_scale='RdYlGn_r',
            title='Vehicle Count by Junction',
            labels={'Vehicle Count': 'Number of Vehicles', 'Junction': 'Junction Name'}
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_signal_timeline(self, historical_data: List[Dict]):
        """Render signal state timeline."""
        if len(historical_data) < 2:
            return
        
        st.subheader("⏱️ Signal State Timeline")
        
        # Prepare data
        timestamps = []
        junctions_data = {name: {'green': [], 'red': []} for name in ['Guindy', 'Velachery', 'Adyar', 'Thiruvanmiyur', 'Tharamani', 'Saidapet']}
        
        for data_point in historical_data[-20:]:  # Last 20 data points
            timestamp = data_point.get('timestamp', '')
            timestamps.append(timestamp)
            
            for junction_name in junctions_data.keys():
                junction_status = data_point.get('junctions', {}).get(junction_name, {})
                signal_a_state = junction_status.get('signal_a', {}).get('state', 'red')
                
                if signal_a_state == 'green':
                    junctions_data[junction_name]['green'].append(1)
                    junctions_data[junction_name]['red'].append(0)
                else:
                    junctions_data[junction_name]['green'].append(0)
                    junctions_data[junction_name]['red'].append(1)
        
        # Create timeline chart
        fig = go.Figure()
        
        colors = {'Guindy': 'blue', 'Velachery': 'green', 'Adyar': 'red', 'Thiruvanmiyur': 'orange', 'Tharamani': 'purple', 'Saidapet': 'cyan'}
        
        for junction_name, color in colors.items():
            fig.add_trace(go.Scatter(
                x=timestamps,
                y=junctions_data[junction_name]['green'],
                mode='lines+markers',
                name=f'{junction_name} (Green)',
                line=dict(color=color, width=3)
            ))
        
        fig.update_layout(
            title='Signal State Over Time',
            xaxis_title='Time',
            yaxis_title='Signal State (1=Green, 0=Red)',
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_gnn_recommendations(self, status: Dict):
        """Render GNN optimization recommendations."""
        st.subheader("🧠 GNN City-Wide Optimization")
        
        gnn_data = status.get('gnn_optimization', {})
        recommendations = gnn_data.get('recommendations', [])
        network_status = gnn_data.get('network_status', {})
        
        # Network statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Vehicles", network_status.get('total_vehicles', 0))
        with col2:
            st.metric("Network Utilization", f"{network_status.get('network_utilization', 0)*100:.1f}%")
        with col3:
            ambulance_count = len(network_status.get('ambulance_junctions', []))
            st.metric("Ambulances", ambulance_count)
        
        # Recommendations
        if recommendations:
            st.write("**Active Recommendations:**")
            for i, rec in enumerate(recommendations, 1):
                priority_color = {'high': '🔴', 'medium': '🟡', 'low': '🟢'}
                priority_icon = priority_color.get(rec.get('priority', 'medium'), '🟡')
                
                st.write(f"{priority_icon} **{rec.get('action', 'Unknown')}**")
                st.write(f"   Reason: {rec.get('reason', 'N/A')}")
                if 'junction' in rec:
                    st.write(f"   Junction: {rec['junction']}")
                elif 'junctions' in rec:
                    st.write(f"   Junctions: {', '.join(rec['junctions'])}")
        else:
            st.info("No active recommendations at this time.")
    
    def run(self):
        """Run the dashboard."""
        self.render_header()
        
        # Sidebar controls
        with st.sidebar:
            st.header("⚙️ Controls")
            auto_refresh = st.checkbox("Auto Refresh", value=True)
            refresh_interval = st.slider("Refresh Interval (seconds)", 1, 30, 10)
            
            if st.button("🔄 Manual Refresh"):
                st.rerun()
            
            if st.button("🛑 Stop System"):
                if self.controller:
                    self.controller.stop()
                st.stop()
        
        # Initialize controller
        self.initialize_controller()
        
        # Get current status
        status = self.controller.get_status()
        
        # Store historical data
        self.historical_data.append(status)
        if len(self.historical_data) > 100:  # Keep last 100 data points
            self.historical_data.pop(0)
        
        # Main content
        st.header("📍 Junction Status")
        
        # Display each junction
        for junction_name in ['Guindy', 'Velachery', 'Adyar', 'Thiruvanmiyur', 'Tharamani', 'Saidapet']:
            self.render_junction_status(junction_name, status)
        
        # Charts section
        col1, col2 = st.columns(2)
        
        with col1:
            self.render_congestion_heatmap(status)
        
        with col2:
            self.render_gnn_recommendations(status)
        
        # Timeline
        self.render_signal_timeline(self.historical_data)
        
        # Auto refresh
        if auto_refresh:
            time.sleep(refresh_interval)
            st.rerun()


def main():
    """Main function to run dashboard."""
    dashboard = TrafficDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()

