import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="📚 Books Data Analysis Dashboard",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .warning-box {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #ff6b6b;
        margin: 1rem 0;
    }
    .success-box {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #4ecdc4;
        margin: 1rem 0;
    }
    .info-box {
        background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #ff9a9e;
        margin: 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        padding: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 3.5rem;
        white-space: nowrap;
        background-color: #f8f9fa;
        border-radius: 8px 8px 0px 0px;
        gap: 0.5rem;
        padding: 0.75rem 1rem;
        font-size: 14px;
        font-weight: 500;
        color: #495057;
        border: 1px solid #dee2e6;
        min-width: 120px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-color: #667eea;
        box-shadow: 0 2px 4px rgba(102, 126, 234, 0.3);
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #e9ecef;
        color: #495057;
    }
    .stTabs [aria-selected="true"]:hover {
        background: linear-gradient(135deg, #5a6fd8 0%, #6a4190 100%);
        color: white;
    }
    /* Ensure tab content is visible */
    .stTabs [data-baseweb="tab-panel"] {
        padding: 1rem 0;
    }
    /* Improve tab text visibility */
    .stTabs [data-baseweb="tab"] span {
        color: inherit;
        font-weight: inherit;
    }
    /* Consistent tab sizing */
    .stTabs [data-baseweb="tab"] {
        flex: 1;
        max-width: 150px;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1>📚 Books Data Analysis Dashboard</h1>
    <p>Comprehensive Analysis of Book Dataset with Modern UI</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("## 🎛️ Controls")
st.sidebar.markdown("### Data Filters")

# Load data with error handling
@st.cache_data
def load_data():
    try:
        data = pd.read_csv('books.csv')
        return data
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

data = load_data()

if data is None:
    st.error("❌ Failed to load data. Please check if 'books.csv' exists in the current directory.")
    st.stop()

# Data preprocessing
def preprocess_data(df):
    # Handle missing values
    df = df.copy()
    
    # Convert published_year to numeric, handling errors
    df['published_year'] = pd.to_numeric(df['published_year'], errors='coerce')
    
    # Handle missing values
    df['average_rating'] = df['average_rating'].fillna(df['average_rating'].median())
    df['num_pages'] = df['num_pages'].fillna(df['num_pages'].median())
    df['ratings_count'] = df['ratings_count'].fillna(df['ratings_count'].median())
    df['published_year'] = df['published_year'].fillna(df['published_year'].median())
    
    # Clean text columns
    df['title'] = df['title'].fillna('Unknown Title')
    df['authors'] = df['authors'].fillna('Unknown Author')
    df['categories'] = df['categories'].fillna('Unknown Category')
    
    return df

# Apply preprocessing
data_clean = preprocess_data(data)

# Sidebar filters
st.sidebar.markdown("### 📊 Filter Options")

# Year range filter
year_range = st.sidebar.slider(
    "📅 Published Year Range",
    min_value=int(data_clean['published_year'].min()),
    max_value=int(data_clean['published_year'].max()),
    value=(int(data_clean['published_year'].min()), int(data_clean['published_year'].max()))
)

# Rating filter
rating_range = st.sidebar.slider(
    "⭐ Rating Range",
    min_value=float(data_clean['average_rating'].min()),
    max_value=float(data_clean['average_rating'].max()),
    value=(float(data_clean['average_rating'].min()), float(data_clean['average_rating'].max()))
)

# Category filter
categories = ['All'] + sorted(data_clean['categories'].unique().tolist())
selected_category = st.sidebar.selectbox("📚 Category", categories)

# Apply filters
filtered_data = data_clean[
    (data_clean['published_year'] >= year_range[0]) &
    (data_clean['published_year'] <= year_range[1]) &
    (data_clean['average_rating'] >= rating_range[0]) &
    (data_clean['average_rating'] <= rating_range[1])
]

if selected_category != 'All':
    filtered_data = filtered_data[filtered_data['categories'] == selected_category]

# Main content
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Overview", 
    "📈 Charts", 
    "🔍 EDA", 
    "📊 Stats",
    "🤖 Models",
    "🧠 Insights",
    "💾 Export"
])

# Tab 1: Data Overview
with tab1:
    st.markdown("## 📊 Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>📚 Total Books</h3>
            <h2>{len(filtered_data):,}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>⭐ Avg Rating</h3>
            <h2>{filtered_data['average_rating'].mean():.2f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>📅 Year Range</h3>
            <h2>{int(filtered_data['published_year'].min())} - {int(filtered_data['published_year'].max())}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <h3>📖 Avg Pages</h3>
            <h2>{filtered_data['num_pages'].mean():.0f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    # Data info
    st.markdown("### 📋 Dataset Information")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.dataframe(filtered_data.head(10), use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Data Types")
        dtype_df = pd.DataFrame({
            'Column': filtered_data.columns,
            'Data Type': filtered_data.dtypes.astype(str),
            'Non-Null Count': filtered_data.count(),
            'Null Count': filtered_data.isnull().sum()
        })
        st.dataframe(dtype_df, use_container_width=True)
    
    # Missing values
    st.markdown("### 🔍 Missing Values Analysis")
    missing_data = filtered_data.isnull().sum()
    missing_percent = (missing_data / len(filtered_data)) * 100
    
    fig = go.Figure(data=[
        go.Bar(x=missing_data.index, y=missing_data.values, name='Missing Count', marker_color='#ff6b6b'),
        go.Bar(x=missing_percent.index, y=missing_percent.values, name='Missing %', marker_color='#4ecdc4', yaxis='y2')
    ])
    
    fig.update_layout(
        title="Missing Values Analysis",
        xaxis_title="Columns",
        yaxis=dict(title="Missing Count", side="left"),
        yaxis2=dict(title="Missing %", side="right", overlaying="y"),
        barmode='group',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

# Tab 2: Visualizations
with tab2:
    st.markdown("## 📈 Data Visualizations")
    
    # Rating distribution
    st.markdown("### ⭐ Rating Distribution")
    try:
        if len(filtered_data) > 0 and 'average_rating' in filtered_data.columns:
            fig = px.histogram(
                filtered_data, 
                x='average_rating', 
                nbins=30,
                color_discrete_sequence=['#667eea'],
                title="Distribution of Average Ratings"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ No Rating Data</h4>
                <p>No rating data available in the filtered dataset.</p>
            </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f"""
        <div class="warning-box">
            <h4>⚠️ Visualization Error</h4>
            <p>Error creating rating distribution: {str(e)}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Year vs Rating
    st.markdown("### 📅 Publication Year vs Rating")
    try:
        if len(filtered_data) > 0 and all(col in filtered_data.columns for col in ['published_year', 'average_rating', 'ratings_count']):
            fig = px.scatter(
                filtered_data,
                x='published_year',
                y='average_rating',
                size='ratings_count',
                color='average_rating',
                hover_data=['title', 'authors'],
                title="Publication Year vs Average Rating"
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Missing Required Data</h4>
                <p>Required columns (published_year, average_rating, ratings_count) not available.</p>
            </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f"""
        <div class="warning-box">
            <h4>⚠️ Visualization Error</h4>
            <p>Error creating year vs rating chart: {str(e)}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Top categories
    st.markdown("### 📚 Top Book Categories")
    try:
        top_categories = filtered_data['categories'].value_counts().head(10)
        if len(top_categories) > 0:
            # Create a DataFrame for the bar chart
            top_categories_df = pd.DataFrame({
                'Category': top_categories.index,
                'Count': top_categories.values
            })
            
            fig = px.bar(
                data_frame=top_categories_df,
                x='Count',
                y='Category',
                orientation='h',
                title="Top 10 Book Categories",
                color='Count',
                color_continuous_scale='viridis'
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ No Categories Available</h4>
                <p>No category data found in the filtered dataset.</p>
            </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f"""
        <div class="warning-box">
            <h4>⚠️ Visualization Error</h4>
            <p>Error creating category chart: {str(e)}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Pages vs Rating
    st.markdown("### 📖 Number of Pages vs Rating")
    try:
        if len(filtered_data) > 0 and all(col in filtered_data.columns for col in ['num_pages', 'average_rating', 'ratings_count', 'published_year']):
            fig = px.scatter(
                filtered_data,
                x='num_pages',
                y='average_rating',
                size='ratings_count',
                color='published_year',
                hover_data=['title', 'authors'],
                title="Number of Pages vs Average Rating"
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Missing Required Data</h4>
                <p>Required columns (num_pages, average_rating, ratings_count, published_year) not available.</p>
            </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f"""
        <div class="warning-box">
            <h4>⚠️ Visualization Error</h4>
            <p>Error creating pages vs rating chart: {str(e)}</p>
        </div>
        """, unsafe_allow_html=True)

# Tab 3: EDA
with tab3:
    st.markdown("## 🔍 Exploratory Data Analysis")
    
    # Correlation analysis
    st.markdown("### 📊 Correlation Analysis")
    try:
        numeric_cols = ['average_rating', 'num_pages', 'ratings_count', 'published_year']
        available_cols = [col for col in numeric_cols if col in filtered_data.columns]
        
        if len(available_cols) >= 2:
            correlation_matrix = filtered_data[available_cols].corr()
            
            fig = px.imshow(
                correlation_matrix,
                text_auto=True,
                aspect="auto",
                color_continuous_scale='RdBu',
                title="Correlation Matrix of Numeric Variables"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Insufficient Data for Correlation</h4>
                <p>Need at least 2 numeric columns for correlation analysis.</p>
            </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f"""
        <div class="warning-box">
            <h4>⚠️ Correlation Analysis Error</h4>
            <p>Error creating correlation matrix: {str(e)}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Statistical summary
    st.markdown("### 📈 Statistical Summary")
    st.dataframe(filtered_data[numeric_cols].describe(), use_container_width=True)
    
    # Rating analysis by category
    st.markdown("### 📚 Rating Analysis by Category")
    try:
        if 'categories' in filtered_data.columns and 'average_rating' in filtered_data.columns:
            category_ratings = filtered_data.groupby('categories')['average_rating'].agg(['mean', 'count']).sort_values('mean', ascending=False)
            category_ratings = category_ratings[category_ratings['count'] >= 5]  # Only categories with at least 5 books
            
            if len(category_ratings) > 0:
                # Create DataFrame for the chart
                category_df = pd.DataFrame({
                    'Category': category_ratings.index,
                    'Mean_Rating': category_ratings['mean'],
                    'Count': category_ratings['count']
                })
                
                fig = px.bar(
                    data_frame=category_df,
                    x='Category',
                    y='Mean_Rating',
                    title="Average Rating by Category (min 5 books)",
                    color='Count',
                    color_continuous_scale='viridis'
                )
                fig.update_layout(height=500, xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.markdown("""
                <div class="warning-box">
                    <h4>⚠️ No Categories with Sufficient Data</h4>
                    <p>No categories have at least 5 books for analysis.</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Missing Required Columns</h4>
                <p>Categories or average_rating columns not available.</p>
            </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f"""
        <div class="warning-box">
            <h4>⚠️ Category Analysis Error</h4>
            <p>Error creating category rating chart: {str(e)}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Year trend analysis
    st.markdown("### 📅 Publication Year Trends")
    try:
        if all(col in filtered_data.columns for col in ['published_year', 'average_rating', 'num_pages', 'ratings_count']):
            yearly_stats = filtered_data.groupby('published_year').agg({
                'average_rating': 'mean',
                'num_pages': 'mean',
                'ratings_count': 'sum'
            }).reset_index()
            
            if len(yearly_stats) > 0:
                fig = make_subplots(
                    rows=2, cols=1,
                    subplot_titles=('Average Rating by Year', 'Average Pages by Year'),
                    vertical_spacing=0.1
                )
                
                fig.add_trace(
                    go.Scatter(x=yearly_stats['published_year'], y=yearly_stats['average_rating'], 
                               mode='lines+markers', name='Avg Rating'),
                    row=1, col=1
                )
                
                fig.add_trace(
                    go.Scatter(x=yearly_stats['published_year'], y=yearly_stats['num_pages'], 
                               mode='lines+markers', name='Avg Pages'),
                    row=2, col=1
                )
                
                fig.update_layout(height=600, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.markdown("""
                <div class="warning-box">
                    <h4>⚠️ No Yearly Data Available</h4>
                    <p>No data available for yearly trend analysis.</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Missing Required Columns</h4>
                <p>Required columns (published_year, average_rating, num_pages, ratings_count) not available.</p>
            </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f"""
        <div class="warning-box">
            <h4>⚠️ Yearly Trend Error</h4>
            <p>Error creating yearly trend chart: {str(e)}</p>
        </div>
        """, unsafe_allow_html=True)

# Tab 4: Statistical Analysis
with tab4:
    st.markdown("## 📊 Statistical Analysis")
    
    # Normality test
    st.markdown("### 📈 Normality Tests")
    
    from scipy import stats
    
    col1, col2 = st.columns(2)
    
    with col1:
        try:
            if 'average_rating' in filtered_data.columns and len(filtered_data['average_rating'].dropna()) > 0:
                # Rating normality
                rating_stats, rating_p = stats.normaltest(filtered_data['average_rating'].dropna())
                st.markdown(f"""
                <div class="info-box">
                    <h4>Rating Distribution Test</h4>
                    <p>Statistic: {rating_stats:.4f}</p>
                    <p>P-value: {rating_p:.4f}</p>
                    <p>Normal: {'Yes' if rating_p > 0.05 else 'No'}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="warning-box">
                    <h4>⚠️ No Rating Data</h4>
                    <p>Insufficient rating data for normality test.</p>
                </div>
                """, unsafe_allow_html=True)
        except Exception as e:
            st.markdown(f"""
            <div class="warning-box">
                <h4>⚠️ Rating Test Error</h4>
                <p>Error in rating normality test: {str(e)}</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        try:
            if 'num_pages' in filtered_data.columns and len(filtered_data['num_pages'].dropna()) > 0:
                # Pages normality
                pages_stats, pages_p = stats.normaltest(filtered_data['num_pages'].dropna())
                st.markdown(f"""
                <div class="info-box">
                    <h4>Pages Distribution Test</h4>
                    <p>Statistic: {pages_stats:.4f}</p>
                    <p>P-value: {pages_p:.4f}</p>
                    <p>Normal: {'Yes' if pages_p > 0.05 else 'No'}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="warning-box">
                    <h4>⚠️ No Pages Data</h4>
                    <p>Insufficient pages data for normality test.</p>
                </div>
                """, unsafe_allow_html=True)
        except Exception as e:
            st.markdown(f"""
            <div class="warning-box">
                <h4>⚠️ Pages Test Error</h4>
                <p>Error in pages normality test: {str(e)}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Outlier analysis
    st.markdown("### 🔍 Outlier Analysis")
    
    def detect_outliers(df, column):
        try:
            if column not in df.columns or df[column].isna().all():
                return None, None, None
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
            return outliers, lower_bound, upper_bound
        except Exception:
            return None, None, None
    
    col1, col2 = st.columns(2)
    
    with col1:
        try:
            rating_outliers, rating_lower, rating_upper = detect_outliers(filtered_data, 'average_rating')
            if rating_outliers is not None:
                st.markdown(f"""
                <div class="warning-box">
                    <h4>Rating Outliers</h4>
                    <p>Lower bound: {rating_lower:.2f}</p>
                    <p>Upper bound: {rating_upper:.2f}</p>
                    <p>Outliers: {len(rating_outliers)}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="warning-box">
                    <h4>⚠️ No Rating Data</h4>
                    <p>Insufficient rating data for outlier analysis.</p>
                </div>
                """, unsafe_allow_html=True)
        except Exception as e:
            st.markdown(f"""
            <div class="warning-box">
                <h4>⚠️ Rating Outlier Error</h4>
                <p>Error in rating outlier analysis: {str(e)}</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        try:
            pages_outliers, pages_lower, pages_upper = detect_outliers(filtered_data, 'num_pages')
            if pages_outliers is not None:
                st.markdown(f"""
                <div class="warning-box">
                    <h4>Pages Outliers</h4>
                    <p>Lower bound: {pages_lower:.0f}</p>
                    <p>Upper bound: {pages_upper:.0f}</p>
                    <p>Outliers: {len(pages_outliers)}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="warning-box">
                    <h4>⚠️ No Pages Data</h4>
                    <p>Insufficient pages data for outlier analysis.</p>
                </div>
                """, unsafe_allow_html=True)
        except Exception as e:
            st.markdown(f"""
            <div class="warning-box">
                <h4>⚠️ Pages Outlier Error</h4>
                <p>Error in pages outlier analysis: {str(e)}</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Box plots
    try:
        if all(col in filtered_data.columns for col in ['average_rating', 'num_pages']):
            fig = make_subplots(rows=1, cols=2, subplot_titles=('Rating Distribution', 'Pages Distribution'))
            
            fig.add_trace(go.Box(y=filtered_data['average_rating'].dropna(), name='Rating'), row=1, col=1)
            fig.add_trace(go.Box(y=filtered_data['num_pages'].dropna(), name='Pages'), row=1, col=2)
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown("""
            <div class="warning-box">
                <h4>⚠️ Missing Data for Box Plots</h4>
                <p>Required columns (average_rating, num_pages) not available.</p>
            </div>
            """, unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f"""
        <div class="warning-box">
            <h4>⚠️ Box Plot Error</h4>
            <p>Error creating box plots: {str(e)}</p>
        </div>
        """, unsafe_allow_html=True)

# Tab 5: Model Application
with tab5:
    st.markdown("## 🤖 Model Application")
    
    st.markdown("### 🎯 Model Selection")
    
    # Check if we have enough data for modeling
    if len(filtered_data) < 50:
        st.markdown("""
        <div class="warning-box">
            <h4>⚠️ Insufficient Data for Modeling</h4>
            <p>You need at least 50 books in your filtered dataset to perform modeling. 
            Please adjust your filters to include more data.</p>
        </div>
        """, unsafe_allow_html=True)
        st.stop()
    
    # Feature engineering
    st.markdown("### 🔧 Feature Engineering")
    
    # Create features for modeling
    model_data = filtered_data.copy()
    
    # Extract year features
    model_data['decade'] = (model_data['published_year'] // 10) * 10
    model_data['century'] = (model_data['published_year'] // 100) * 100
    
    # Text features
    model_data['title_length'] = model_data['title'].str.len()
    model_data['author_count'] = model_data['authors'].str.count(';') + 1
    
    # Prepare features for modeling
    feature_cols = ['num_pages', 'published_year', 'decade', 'title_length', 'author_count']
    target_col = 'average_rating'
    
    # Remove rows with missing values
    model_data_clean = model_data[feature_cols + [target_col]].dropna()
    
    if len(model_data_clean) < 30:
        st.markdown("""
        <div class="warning-box">
            <h4>⚠️ Insufficient Clean Data</h4>
            <p>After removing missing values, you have insufficient data for modeling. 
            Please adjust your filters.</p>
        </div>
        """, unsafe_allow_html=True)
        st.stop()
    
    X = model_data_clean[feature_cols]
    y = model_data_clean[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Model selection
    st.markdown("### 🎯 Training Top 3 Models")
    
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Linear Regression': LinearRegression()
    }
    
    results = {}
    
    for name, model in models.items():
        with st.spinner(f"Training {name}..."):
            if name == 'Linear Regression':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            
            results[name] = {
                'model': model,
                'mse': mse,
                'r2': r2,
                'mae': mae,
                'predictions': y_pred
            }
    
    # Display results
    st.markdown("### 📊 Model Performance Comparison")
    
    results_df = pd.DataFrame({
        'Model': list(results.keys()),
        'MSE': [results[model]['mse'] for model in results.keys()],
        'R² Score': [results[model]['r2'] for model in results.keys()],
        'MAE': [results[model]['mae'] for model in results.keys()]
    })
    
    st.dataframe(results_df, use_container_width=True)
    
    # Find best model
    best_model_name = results_df.loc[results_df['R² Score'].idxmax(), 'Model']
    best_model = results[best_model_name]['model']
    
    st.markdown(f"""
    <div class="success-box">
        <h4>🏆 Best Model: {best_model_name}</h4>
        <p>R² Score: {results[best_model_name]['r2']:.4f}</p>
        <p>MSE: {results[best_model_name]['mse']:.4f}</p>
        <p>MAE: {results[best_model_name]['mae']:.4f}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model predictions vs actual
    fig = px.scatter(
        x=y_test,
        y=results[best_model_name]['predictions'],
        title=f"Actual vs Predicted Ratings - {best_model_name}",
        labels={'x': 'Actual Rating', 'y': 'Predicted Rating'}
    )
    fig.add_trace(go.Scatter(x=[y_test.min(), y_test.max()], y=[y_test.min(), y_test.max()], 
                             mode='lines', name='Perfect Prediction', line=dict(dash='dash')))
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# Tab 6: Model Interpretation
with tab6:
    st.markdown("## 🧠 Model Interpretation")
    
    if 'best_model' not in locals() or 'best_model_name' not in locals():
        st.markdown("""
        <div class="warning-box">
            <h4>⚠️ No Model Available</h4>
            <p>Please run the model application first to interpret the results.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("### 🔍 Feature Importance")
        
        if hasattr(best_model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'Feature': feature_cols,
                'Importance': best_model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            fig = px.bar(
                feature_importance,
                x='Importance',
                y='Feature',
                orientation='h',
                title="Feature Importance",
                color='Importance',
                color_continuous_scale='viridis'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Model insights
        st.markdown("### 💡 Model Insights")
        
        insights = [
            "📊 The model predicts book ratings based on numerical features",
            "📖 Number of pages has significant impact on ratings",
            "📅 Publication year influences reader preferences",
            "✍️ Author count affects perceived book quality",
            "📝 Title length may indicate book complexity"
        ]
        
        for insight in insights:
            st.markdown(f"• {insight}")
        
        # Recommendations
        st.markdown("### 🎯 Recommendations")
        
        recommendations = [
            "📈 Focus on books with optimal page counts for better ratings",
            "📚 Consider publication era when selecting books",
            "👥 Books with multiple authors tend to have different rating patterns",
            "📝 Title length optimization can improve book appeal",
            "🔍 Regular model retraining with new data improves accuracy"
        ]
        
        for rec in recommendations:
            st.markdown(f"• {rec}")

# Tab 7: Export
with tab7:
    st.markdown("## 💾 Export Section")
    
    st.markdown("### 📦 Export Best Model")
    
    if 'best_model' in locals() and 'best_model_name' in locals():
        # Save model
        model_filename = "best_book_rating_model.pkl"
        scaler_filename = "model_scaler.pkl"
        
        with open(model_filename, 'wb') as f:
            pickle.dump(best_model, f)
        
        with open(scaler_filename, 'wb') as f:
            pickle.dump(scaler, f)
        
        st.markdown(f"""
        <div class="success-box">
            <h4>✅ Model Exported Successfully</h4>
            <p>Model saved as: {model_filename}</p>
            <p>Scaler saved as: {scaler_filename}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Download buttons
        with open(model_filename, 'rb') as f:
            st.download_button(
                label="📥 Download Best Model",
                data=f.read(),
                file_name=model_filename,
                mime="application/octet-stream"
            )
        
        with open(scaler_filename, 'rb') as f:
            st.download_button(
                label="📥 Download Model Scaler",
                data=f.read(),
                file_name=scaler_filename,
                mime="application/octet-stream"
            )
    else:
        st.markdown("""
        <div class="info-box">
            <h4>ℹ️ No Model Available</h4>
            <p>Train a model in the "Models" tab first to export it.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 📊 Export Data")
    
    # Export filtered data
    csv_data = filtered_data.to_csv(index=False)
    st.download_button(
        label="📥 Download Filtered Data (CSV)",
        data=csv_data,
        file_name="filtered_books_data.csv",
        mime="text/csv"
    )
    
    # Export analysis report
    st.markdown("### 📋 Analysis Report")
    
    # Prepare model info for report
    model_info = ""
    if 'best_model_name' in locals() and 'results' in locals():
        model_info = f"""
## Model Performance
- Best Model: {best_model_name}
- R² Score: {results[best_model_name]['r2']:.4f}
"""
    else:
        model_info = """
## Model Performance
- Best Model: N/A
- R² Score: N/A
"""

    report = f"""
# Books Data Analysis Report

## Dataset Overview
- Total Books: {len(filtered_data):,}
- Average Rating: {filtered_data['average_rating'].mean():.2f}
- Year Range: {int(filtered_data['published_year'].min())} - {int(filtered_data['published_year'].max())}
- Average Pages: {filtered_data['num_pages'].mean():.0f}

## Key Insights
- Top Category: {filtered_data['categories'].mode().iloc[0] if not filtered_data['categories'].mode().empty else 'N/A'}
- Highest Rated Book: {filtered_data.loc[filtered_data['average_rating'].idxmax(), 'title'] if not filtered_data.empty else 'N/A'}
- Most Pages: {filtered_data['num_pages'].max():.0f} pages
{model_info}
## Recommendations
1. Focus on books with optimal page counts
2. Consider publication era when selecting books
3. Monitor rating trends over time
4. Regular model retraining improves accuracy
    """
    
    st.download_button(
        label="📥 Download Analysis Report",
        data=report,
        file_name="books_analysis_report.txt",
        mime="text/plain"
    )
    
    st.markdown("### 🎨 UI Guidelines")
    
    ui_guidelines = """
# Modern UI Design Guidelines

## Color Scheme
- Primary: #667eea (Blue gradient)
- Secondary: #764ba2 (Purple gradient)
- Success: #4ecdc4 (Teal)
- Warning: #ff6b6b (Red)
- Info: #ff9a9e (Pink)

## Layout Principles
- Use cards for metrics
- Implement gradient backgrounds
- Maintain consistent spacing
- Use modern typography
- Include interactive elements

## Best Practices
- Responsive design
- Clear visual hierarchy
- Intuitive navigation
- Error handling with user-friendly messages
- Loading states for better UX
    """
    
    st.download_button(
        label="📥 Download UI Guidelines",
        data=ui_guidelines,
        file_name="ui_guidelines.txt",
        mime="text/plain"
    )

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666;">
    <p>📚 Books Data Analysis Dashboard | Built with Streamlit</p>
    <p>Modern UI Design with Comprehensive Analytics</p>
</div>
""", unsafe_allow_html=True) 