import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)
import io
import traceback

# --- CONFIGURATION ---
st.set_page_config(page_title="AI Dataset Intelligence", layout="wide", page_icon="🧠")

# Custom CSS for a premium look
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    .reportview-container .main .block-container { padding-top: 2rem; }
    h1, h2, h3 { color: #1e293b; font-family: 'Inter', sans-serif; }
    .stAlert { border-radius: 10px; }
    </style>
""", unsafe_allow_html=True)

# --- CORE ENGINE CLASSES ---

class DatasetIntelligence:
    """Handles the automated understanding and analysis of the dataset."""
    
    def __init__(self, df):
        self.df = df
        self.stats = {}
        self.health_score = 100
        self.target_col = None
        self.problem_type = None
        
    def analyze_columns(self):
        analysis = []
        for col in self.df.columns:
            dtype = self.df[col].dtype
            unique_vals = self.df[col].nunique()
            missing = self.df[col].isnull().sum()
            missing_pct = (missing / len(self.df)) * 100
            
            # Simple Type Detection
            if pd.api.types.is_numeric_dtype(dtype):
                col_type = "Numerical"
            elif pd.api.types.is_bool_dtype(dtype):
                col_type = "Boolean"
            elif pd.api.types.is_datetime64_any_dtype(dtype):
                col_type = "Datetime"
            else:
                col_type = "Categorical"
                
            analysis.append({
                "Column": col,
                "Type": col_type,
                "Unique": unique_vals,
                "Missing": f"{missing} ({missing_pct:.1f}%)",
                "Health": "✅" if missing_pct < 5 else "⚠️" if missing_pct < 20 else "❌"
            })
        return pd.DataFrame(analysis)

    def detect_target(self):
        """Heuristic-based target variable detection."""
        keywords = ['target', 'label', 'churn', 'price', 'sales', 'output', 'y', 'class', 'category', 'status']
        cols = self.df.columns.tolist()
        
        # 1. Keyword match
        for col in cols:
            if any(key in col.lower() for key in keywords):
                self.target_col = col
                return col, "Keyword match (Semantics)"
        
        # 2. Last column default
        self.target_col = cols[-1]
        return cols[-1], "Position default (Last Column)"

    def identify_problem(self, target):
        """Determines if the task is classification or regression."""
        y = self.df[target]
        unique_count = y.nunique()
        dtype = y.dtype
        
        if pd.api.types.is_numeric_dtype(dtype) and unique_count > 15:
            self.problem_type = "Regression"
            reasoning = "Target is numerical with high cardinality."
        else:
            self.problem_type = "Classification"
            reasoning = f"Target has {unique_count} distinct categories."
            
        return self.problem_type, reasoning

class AutoMLCore:
    """Handles preprocessing, model selection, training, and evaluation."""
    
    def __init__(self, df, target, problem_type):
        self.df = df.copy()
        self.target = target
        self.problem_type = problem_type
        self.model = None
        self.metrics = {}
        self.feature_importance = None
        
    def preprocess(self):
        df = self.df.copy()
        
        # 1. Drop columns with too many missing values or single unique value
        for col in df.columns:
            if df[col].isnull().mean() > 0.5 or df[col].nunique() <= 1:
                df.drop(columns=[col], inplace=True)
        
        # 2. Handle missing values
        for col in df.columns:
            if df[col].isnull().any():
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mode()[0])
        
        # 3. Encoding
        le = LabelEncoder()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            df[col] = le.fit_transform(df[col].astype(str))
            
        return df

    def select_model(self):
        """Recommends model based on dataset characteristics."""
        n_samples = len(self.df)
        if self.problem_type == "Classification":
            if n_samples < 5000:
                return RandomForestClassifier(n_estimators=100, random_state=42), "Random Forest (Robust for small-mid datasets)"
            else:
                return GradientBoostingClassifier(random_state=42), "Gradient Boosting (High performance for large data)"
        else:
            if n_samples < 5000:
                return RandomForestRegressor(n_estimators=100, random_state=42), "Random Forest Regressor"
            else:
                return GradientBoostingRegressor(random_state=42), "Gradient Boosting Regressor"

    def train_and_evaluate(self):
        processed_df = self.preprocess()
        X = processed_df.drop(columns=[self.target])
        y = processed_df[self.target]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.model, model_name = self.select_model()
        self.model.fit(X_train_scaled, y_train)
        y_pred = self.model.predict(X_test_scaled)
        
        if self.problem_type == "Classification":
            self.metrics = {
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, average='weighted'),
                "Recall": recall_score(y_test, y_pred, average='weighted'),
                "F1 Score": f1_score(y_test, y_pred, average='weighted')
            }
            if hasattr(self.model, "predict_proba") and len(np.unique(y)) == 2:
                self.metrics["ROC AUC"] = roc_auc_score(y_test, self.model.predict_proba(X_test_scaled)[:, 1])
        else:
            self.metrics = {
                "MAE": mean_absolute_error(y_test, y_pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
                "R² Score": r2_score(y_test, y_pred)
            }
            
        # Feature Importance
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'Feature': X.columns,
                'Importance': self.model.feature_importances_
            }).sort_values(by='Importance', ascending=False)
            
        return model_name, X_test, y_test, y_pred

# --- UI LOGIC ---

def main():
    st.title("🧠 AI Dataset Intelligence & AutoML")
    st.markdown("Upload any CSV. Our AI will understand it, visualize it, and build the best model for you automatically.")

    uploaded_file = st.file_uploader("Drop your CSV file here", type="csv")

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            intel = DatasetIntelligence(df)
            
            # --- SECTION 1: DATASET OVERVIEW ---
            st.header("1. Dataset Intelligence Summary")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Rows", df.shape[0])
            col2.metric("Columns", df.shape[1])
            col3.metric("Duplicates", df.duplicated().sum())
            col4.metric("Missing Cells", df.isnull().sum().sum())
            
            with st.expander("View Raw Data Preview"):
                st.dataframe(df.head(10), use_container_width=True)

            # Column Analysis
            col_analysis = intel.analyze_columns()
            st.subheader("Data Quality & Type Analysis")
            st.dataframe(col_analysis, use_container_width=True)

            # --- SECTION 2: TARGET & PROBLEM DETECTION ---
            st.header("2. Target & Logic Identification")
            target_col, reason = intel.detect_target()
            prob_type, prob_reason = intel.identify_problem(target_col)
            
            c1, c2 = st.columns(2)
            with c1:
                st.info(f"**Detected Target:** `{target_col}`")
                st.write(f"**Reasoning:** {reason}")
                # Allow user override
                new_target = st.selectbox("Is this correct? (Or select manually)", df.columns.tolist(), index=df.columns.get_loc(target_col))
                if new_target != target_col:
                    target_col = new_target
                    prob_type, prob_reason = intel.identify_problem(target_col)
            
            with c2:
                st.success(f"**Problem Type:** {prob_type}")
                st.write(f"**Reasoning:** {prob_reason}")

            # --- SECTION 3: AUTOMATED VISUALIZATION ---
            st.header("3. Advanced Visual Insights")
            tabs = st.tabs(["Target Distribution", "Correlations", "Missing Values", "Numerical Distribution"])
            
            with tabs[0]:
                if prob_type == "Classification":
                    fig = px.pie(df, names=target_col, title=f"Distribution of {target_col}", hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
                else:
                    fig = px.histogram(df, x=target_col, title=f"Distribution of {target_col}", marginal="box")
                st.plotly_chart(fig, use_container_width=True)
                
            with tabs[1]:
                numeric_df = df.select_dtypes(include=[np.number])
                if not numeric_df.empty:
                    corr = numeric_df.corr()
                    fig = px.imshow(corr, text_auto=True, aspect="auto", title="Feature Correlation Heatmap", color_continuous_scale='RdBu_r')
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.write("No numerical columns for correlation.")
                    
            with tabs[2]:
                missing_data = df.isnull().sum()
                missing_data = missing_data[missing_data > 0]
                if not missing_data.empty:
                    fig = px.bar(x=missing_data.index, y=missing_data.values, labels={'x':'Column', 'y':'Missing Count'}, title="Missing Data Count")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.success("Perfect Health! No missing values found.")

            with tabs[3]:
                num_cols = df.select_dtypes(include=[np.number]).columns[:5] # Limit for UI
                selected_col = st.selectbox("Select feature to view distribution", num_cols)
                fig = px.violin(df, y=selected_col, box=True, points="all", title=f"{selected_col} Distribution")
                st.plotly_chart(fig, use_container_width=True)

            # --- SECTION 4: AUTOML ENGINE ---
            st.header("4. AutoML Training & Evaluation")
            with st.status("Running AI Engine: Preprocessing, Scaling, and Training...", expanded=True) as status:
                engine = AutoMLCore(df, target_col, prob_type)
                model_name, X_test, y_test, y_pred = engine.train_and_evaluate()
                status.update(label="Training Complete!", state="complete", expanded=False)
            
            st.subheader(f"Model Selected: {model_name}")
            
            m_cols = st.columns(len(engine.metrics))
            for i, (m_name, m_val) in enumerate(engine.metrics.items()):
                m_cols[i].metric(m_name, f"{m_val:.3f}")
            
            # Feature Importance
            if engine.feature_importance is not None:
                st.subheader("Key Drivers (Feature Importance)")
                fig = px.bar(engine.feature_importance, x='Importance', y='Feature', orientation='h', title="What factors drive the predictions?")
                st.plotly_chart(fig, use_container_width=True)

            # --- SECTION 5: AI EXPLANATION ---
            st.header("5. Natural Language Interpretation")
            with st.container():
                st.markdown(f"""
                ### 📝 AI Data Analyst Report
                **Executive Summary:**
                The dataset contains **{len(df)}** records across **{len(df.columns)}** features. 
                We have successfully modeled the target variable **'{target_col}'** as a **{prob_type}** task.
                
                **Model Performance:**
                The selected model (**{model_name}**) achieved an overall score of **{list(engine.metrics.values())[0]:.2%}**. 
                This suggests the model is {'performing exceptionally well' if list(engine.metrics.values())[0] > 0.8 else 'moderately effective'} in identifying patterns.
                
                **Key Insights:**
                1. **Data Health:** The dataset health is overall good, with {df.isnull().sum().sum()} missing values addressed via median/mode imputation.
                2. **Top Influencer:** The feature **'{engine.feature_importance.iloc[0]['Feature']}'** is the strongest predictor for {target_col}.
                3. **Recommendation:** {'This model is ready for deployment' if list(engine.metrics.values())[0] > 0.7 else 'We recommend collecting more high-quality features to improve the signal-to-noise ratio'}.
                """)

        except Exception as e:
            st.error("An error occurred during processing.")
            st.code(traceback.format_exc())

if __name__ == "__main__":
    main()