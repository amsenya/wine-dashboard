import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. Page Configuration & Data Loading
# ==========================================
st.set_page_config(page_title="Wine Dataset Explorer", page_icon="🍷", layout="wide")

@st.cache_data
def load_data():
    """Loads the Wine dataset and formats it into a Pandas DataFrame."""
    wine = load_wine()
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    df['target'] = wine.target
    # Map target integers to readable class names for neater visualizations
    df['class_name'] = df['target'].map({0: 'Class 0', 1: 'Class 1', 2: 'Class 2'})
    return df, wine.feature_names

df, feature_names = load_data()

# ==========================================
# 2. Global Controls & Filters (Sidebar)
# ==========================================
st.sidebar.header("Controls & Filters")

# View Mode Selector
view_mode = st.sidebar.radio(
    "Select View Mode",
    ["Exploratory Data Analysis", "Chemical Profiling", "Dimensionality Reduction (PCA)"]
)

st.sidebar.markdown("---")

# Class Filter
selected_classes = st.sidebar.multiselect(
    "Filter by Wine Class",
    options=['Class 0', 'Class 1', 'Class 2'],
    default=['Class 0', 'Class 1', 'Class 2']
)

# Apply the filter to the dataframe
filtered_df = df[df['class_name'].isin(selected_classes)]

# Prevent errors if all classes are deselected
if filtered_df.empty:
    st.warning("Please select at least one wine class from the sidebar.")
    st.stop()

# ==========================================
# 3. High-Level Summary 
# ==========================================
st.title("🍷 Wine Dataset Interactive Dashboard")
st.markdown("Explore the chemical properties of three distinct wine varieties.")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Total Samples Selected", len(filtered_df))
with col2:
    st.metric("Average Alcohol %", f"{filtered_df['alcohol'].mean():.2f}")
with col3:
    dominant_class = filtered_df['class_name'].mode()[0]
    st.metric("Dominant Class", dominant_class)

st.markdown("---")

# ==========================================
# 4. Main Display Area based on View Mode
# ==========================================

if view_mode == "Exploratory Data Analysis":
    st.subheader("Dynamic Scatter Plot")
    st.markdown("Compare two chemical properties to see how the wine classes group together.")
    
    # Feature Selectors
    col_x, col_y = st.columns(2)
    with col_x:
        x_axis = st.selectbox("Select X-Axis Feature", feature_names, index=0)
    with col_y:
        y_axis = st.selectbox("Select Y-Axis Feature", feature_names, index=9) # Default to color_intensity
        
    # Scatter Plot
    fig_scatter = px.scatter(
        filtered_df, x=x_axis, y=y_axis, color="class_name",
        title=f"{x_axis.capitalize()} vs {y_axis.capitalize()}",
        hover_data=['alcohol', 'malic_acid', 'ash'], # Extra tooltips on hover
        template="plotly_white"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

elif view_mode == "Chemical Profiling":
    st.subheader("Distribution & Correlation")
    
    col_box, col_heat = st.columns([1, 1])
    
    with col_box:
        st.markdown("**Feature Distribution**")
        profile_feature = st.selectbox("Select Feature to Profile", feature_names)
        # Box Plot
        fig_box = px.box(
            filtered_df, x="class_name", y=profile_feature, color="class_name",
            title=f"Distribution of {profile_feature.capitalize()} by Class"
        )
        st.plotly_chart(fig_box, use_container_width=True)
        
    with col_heat:
        st.markdown("**Correlation Matrix**")
        st.info("💡 **Tip:** Collapse the sidebar on the left to expand this heatmap for better visibility.")
        # Compute correlation on the continuous features only
        corr_matrix = filtered_df[feature_names].corr()
        # Heatmap
        fig_heat = px.imshow(
            corr_matrix, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Feature Correlation Heatmap"
        )
        st.plotly_chart(fig_heat, use_container_width=True)

elif view_mode == "Dimensionality Reduction (PCA)":
    st.subheader("Principal Component Analysis (PCA)")
    st.markdown("""
    PCA reduces the 13 continuous chemical features down to 2 principal components. 
    This allows us to visualize how cleanly the algorithm can separate the wine classes in a 2D space.
    """)
    
    # Extract features for the selected data
    X = filtered_df[feature_names]
    
    # Standardize the features before applying PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply PCA
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)
    
    # Add components back to the dataframe for plotting
    pca_df = filtered_df.copy()
    pca_df['Principal Component 1'] = components[:, 0]
    pca_df['Principal Component 2'] = components[:, 1]
    
    # PCA Scatter Plot
    fig_pca = px.scatter(
        pca_df, x='Principal Component 1', y='Principal Component 2', color='class_name',
        title="2D PCA Cluster Separation",
        hover_data=feature_names,
        template="plotly_white"
    )
    st.plotly_chart(fig_pca, use_container_width=True)
    
    # Show explained variance
    variance = pca.explained_variance_ratio_
    st.info(f"**Explained Variance:** PC1 captures {variance[0]*100:.1f}% of the variance, and PC2 captures {variance[1]*100:.1f}%.")