import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression

# --- Page Configuration ---
st.set_page_config(
    page_title="Linear Regression Analysis",
    layout="wide"
)

# --- State Management ---
if 'm_val' not in st.session_state:
    st.session_state.m_val = 1.0
if 'b_val' not in st.session_state:
    st.session_state.b_val = 0.0

# --- Data Generation Function ---
def generate_data(n_points, noise, slope, intercept, outlier_ratio=0):
    np.random.seed(42)
    X = np.linspace(0, 10, n_points)
    y = slope * X + intercept + np.random.normal(0, noise, n_points)
    
    if outlier_ratio > 0:
        n_outliers = int(n_points * (outlier_ratio / 100))
        outlier_indices = np.random.choice(range(n_points), n_outliers, replace=False)
        y[outlier_indices] += np.random.choice([-1, 1], n_outliers) * (noise * 5 + 10)
        
    return X, y

# --- Sidebar Controls ---
with st.sidebar:
    st.title("Controls")
    
    st.subheader("Dataset Parameters")
    n_points = st.slider("Number of Points", 10, 500, 100)
    true_slope = st.slider("True Slope", -5.0, 5.0, 1.5, 0.1)
    true_intercept = st.slider("True Intercept", -10.0, 10.0, 2.0, 0.5)
    noise_level = st.slider("Noise Level", 0.0, 5.0, 1.0, 0.1)
    outlier_percent = st.slider("Outlier %", 0, 50, 0)
    
    st.subheader("Manual Fit Controls")
    m_slider = st.slider("Manual Slope (m)", -10.0, 10.0, float(st.session_state.m_val), 0.1)
    b_slider = st.slider("Manual Intercept (b)", -20.0, 20.0, float(st.session_state.b_val), 0.5)
    
    st.session_state.m_val = m_slider
    st.session_state.b_val = b_slider

# Generate Data
X, y = generate_data(n_points, noise_level, true_slope, true_intercept, outlier_percent)

# --- Title Section ---
st.title("Linear Regression Visualizer")
st.write("An interactive system to visualize how a model fits data, minimizes error, and converges to an optimal solution.")

# --- Tabs ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Data and Fitting", 
    "Loss and Residuals", 
    "Loss Landscape", 
    "Gradient Descent",
    "Noise and Outliers"
])

# ---------------------------------------------------------
# Tab 1: Data Distribution & Line Fitting
# ---------------------------------------------------------
with tab1:
    st.header("1. Line Fitting")
    col1, col2 = st.columns([3, 1])
    
    with col2:
        st.write("**Concept**: Linear Regression finds parameters m and b for the line y = mx + b.")
        st.write("### Current Model")
        st.latex(f"y = {st.session_state.m_val:.2f}x + {st.session_state.b_val:.2f}")
        
    with col1:
        y_pred = st.session_state.m_val * X + st.session_state.b_val
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Data Points', marker=dict(color='blue', opacity=0.5)))
        fig.add_trace(go.Scatter(x=X, y=y_pred, mode='lines', name='Manual Fit', line=dict(color='red', width=2)))
        
        reg = LinearRegression().fit(X.reshape(-1, 1), y)
        y_optimal = reg.predict(X.reshape(-1, 1))
        fig.add_trace(go.Scatter(x=X, y=y_optimal, mode='lines', name='Optimal Fit', line=dict(color='green', width=1, dash='dot')))
        
        fig.update_layout(xaxis_title="X", yaxis_title="y", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# Tab 2: Error / Loss Function (MSE)
# ---------------------------------------------------------
with tab2:
    st.header("2. Mean Squared Error")
    
    y_pred = st.session_state.m_val * X + st.session_state.b_val
    mse = np.mean((y - y_pred)**2)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = go.Figure()
        for i in range(len(X)):
            fig.add_trace(go.Scatter(
                x=[X[i], X[i]], y=[y[i], y_pred[i]],
                mode='lines', line=dict(color='gray', width=1),
                showlegend=False
            ))
        fig.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Data', marker=dict(color='blue')))
        fig.add_trace(go.Scatter(x=X, y=y_pred, mode='lines', name='Fit', line=dict(color='red')))
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.metric("MSE", f"{mse:.4f}")
        st.write("The vertical lines represent the residuals (errors). MSE is the average of these squared differences.")

# ---------------------------------------------------------
# Tab 3: Loss Surface (Parameter Space)
# ---------------------------------------------------------
with tab3:
    st.header("3. Loss Landscape")
    
    m_range = np.linspace(true_slope - 4, true_slope + 4, 30)
    b_range = np.linspace(true_intercept - 10, true_intercept + 10, 30)
    M, B = np.meshgrid(m_range, b_range)
    Z = np.zeros(M.shape)
    
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            Z[i, j] = np.mean((y - (M[i, j] * X + B[i, j]))**2)
            
    col1, col2 = st.columns(2)
    
    with col1:
        fig_contour = go.Figure(data=go.Contour(
            z=Z, x=m_range, y=b_range, 
            colorscale='YlGnBu'
        ))
        fig_contour.add_trace(go.Scatter(
            x=[st.session_state.m_val], y=[st.session_state.b_val],
            mode='markers', marker=dict(color='red', size=10, symbol='x')
        ))
        fig_contour.update_layout(xaxis_title="Slope (m)", yaxis_title="Intercept (b)", template="plotly_white")
        st.plotly_chart(fig_contour, use_container_width=True)
        
    with col2:
        fig_3d = go.Figure(data=[go.Surface(z=Z, x=m_range, y=b_range, colorscale='YlGnBu')])
        fig_3d.update_layout(scene=dict(xaxis_title='m', yaxis_title='b', zaxis_title='MSE'), template="plotly_white")
        st.plotly_chart(fig_3d, use_container_width=True)

# ---------------------------------------------------------
# Tab 4: Gradient Descent (Optimization)
# ---------------------------------------------------------
with tab4:
    st.header("4. Gradient Descent")
    
    col_ctrl, col_viz = st.columns([1, 2])
    
    with col_ctrl:
        learning_rate = st.selectbox("Learning Rate", options=[0.001, 0.01, 0.05, 0.1], index=1)
        iterations = st.number_input("Iterations", 1, 500, 50)
        run_gd = st.button("Run Optimizer")
        
    if run_gd:
        history = []
        curr_m, curr_b = -5.0, -5.0
        n = len(X)
        for i in range(iterations):
            y_pred_gd = curr_m * X + curr_b
            history.append((curr_m, curr_b, np.mean((y - y_pred_gd)**2)))
            dm = (-2/n) * np.sum(X * (y - y_pred_gd))
            db = (-2/n) * np.sum(y - y_pred_gd)
            curr_m -= learning_rate * dm
            curr_b -= learning_rate * db
        hist_df = pd.DataFrame(history, columns=['m', 'b', 'loss'])
        
        fig_path = go.Figure(data=go.Contour(z=Z, x=m_range, y=b_range, colorscale='YlGnBu'))
        fig_path.add_trace(go.Scatter(x=hist_df['m'], y=hist_df['b'], mode='lines', line=dict(color='red')))
        fig_path.update_layout(template="plotly_white")
        st.plotly_chart(fig_path, use_container_width=True)
        
        fig_loss = px.line(hist_df, y='loss', title="Loss reduction")
        fig_loss.update_layout(template="plotly_white")
        st.plotly_chart(fig_loss, use_container_width=True)

# ---------------------------------------------------------
# Tab 5: Noise & Outliers
# ---------------------------------------------------------
with tab5:
    st.header("5. Outliers")
    
    # Clean Reference
    X_clean, y_clean = generate_data(n_points, noise_level, true_slope, true_intercept, 0)
    reg_clean = LinearRegression().fit(X_clean.reshape(-1, 1), y_clean)
    reg_current = LinearRegression().fit(X.reshape(-1, 1), y)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Data'))
    fig.add_trace(go.Scatter(x=X, y=reg_clean.predict(X.reshape(-1, 1)), name='True Trend', line=dict(dash='dash', color='gray')))
    fig.add_trace(go.Scatter(x=X, y=reg_current.predict(X.reshape(-1, 1)), name='Fitted Model', line=dict(color='red')))
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    st.write("Linear Regression is sensitive to outliers because large errors are squared.")
