import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.decomposition import PCA


# -----------------------------------------------------------------------------
# Page setup and project paths
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="App User Behavior Segmentation",
    page_icon="📊",
    layout="wide",
)

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == 'outputs' else SCRIPT_DIR
MODEL_PATH = BASE_DIR / "Model" / "app_user_behavior_kmeans.pkl"
DATA_PATH = BASE_DIR / "dataset" / "app_user_behavior_cleaned.csv"


@st.cache_resource
def load_model_bundle(path: str):
    """Load the existing dictionary bundle without changing its structure."""
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise TypeError("The saved model file must contain the existing dictionary bundle.")
    required = {"model", "scaler", "feature_names"}
    missing = required.difference(bundle)
    if missing:
        raise KeyError(f"Model bundle is missing required keys: {', '.join(sorted(missing))}")
    return bundle["model"], bundle["scaler"], list(bundle["feature_names"])


@st.cache_data
def load_dataset(path: str):
    return pd.read_csv(path)


@st.cache_data
def project_to_pca(scaled_values):
    """Cache the 2D projection so dashboard controls do not refit PCA."""
    reducer = PCA(n_components=2)
    coordinates = reducer.fit_transform(scaled_values)
    return coordinates, reducer.explained_variance_ratio_


try:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model bundle not found: {MODEL_PATH}")
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Cleaned CSV not found: {DATA_PATH}")
    kmeans_model, scaler, feature_names = load_model_bundle(str(MODEL_PATH))
    df = load_dataset(str(DATA_PATH))
except Exception as exc:
    st.error(f"Unable to load project files: {exc}")
    st.info("Keep app.py beside the Model/ and dataset/ folders shown in the project structure.")
    st.stop()

if not feature_names:
    st.error("The model bundle has an empty feature_names list.")
    st.stop()

missing_features = [name for name in feature_names if name not in df.columns]
if missing_features:
    st.error("The cleaned CSV is missing clustering features: " + ", ".join(missing_features))
    st.stop()

# Match training column order exactly; fail visibly on invalid/non-numeric values.
try:
    model_features = df.loc[:, feature_names].apply(pd.to_numeric, errors="raise")
    if model_features.isna().any().any():
        raise ValueError("Clustering feature columns contain missing values.")
    scaled_features = scaler.transform(model_features)
except Exception as exc:
    st.error(f"Could not prepare the CSV with the saved scaler: {exc}")
    st.stop()

# Generate row-level labels from the saved estimator when the cleaned CSV has none.
# If labels already exist, keep them (and normalize to integers for charting).
if "cluster" not in df.columns:
    df["cluster"] = kmeans_model.predict(scaled_features).astype(int)
else:
    try:
        df["cluster"] = pd.to_numeric(df["cluster"], errors="raise").astype(int)
    except Exception as exc:
        st.error(f"The existing cluster column is not valid numeric cluster IDs: {exc}")
        st.stop()

cluster_ids = sorted(df["cluster"].dropna().unique().tolist())
if not cluster_ids:
    st.error("No cluster labels are available for the cleaned dataset.")
    st.stop()

# PCA is a display projection of the same scaled model features. It does not
# retrain K-Means or alter the saved model.
if len(df) < 2:
    st.error("At least two customer rows are required to calculate a PCA projection.")
    st.stop()
try:
    pca_coords, pca_variance = project_to_pca(scaled_features)
    df["PCA1"], df["PCA2"] = pca_coords[:, 0], pca_coords[:, 1]
except Exception as exc:
    st.error(f"Could not calculate the PCA display projection: {exc}")
    st.stop()

cluster_counts = df["cluster"].value_counts().sort_index()
cluster_percent = (cluster_counts / len(df) * 100).round(2)
profile = df.groupby("cluster")[feature_names].mean()
overall = model_features.mean()


def get_cluster_name(cluster_id):
    """Use the strongest measured profile differences for concise segment names."""
    values = profile[feature_names]

    if "avg_session_duration_min" in feature_names:
        durations = values["avg_session_duration_min"]
        median_duration = durations.median()
        if durations.loc[cluster_id] == durations.max() and durations.max() > median_duration * 1.5:
            return "Long-Session Users"

    if "crash_events_last_30_days" in feature_names:
        crashes = values["crash_events_last_30_days"]
        median_crashes = crashes.median()
        if crashes.loc[cluster_id] == crashes.max() and crashes.max() > median_crashes + 0.25:
            return "Higher-Crash Users"

    if "days_since_last_login" in feature_names:
        recency = values["days_since_last_login"]
        median_recency = recency.median()
        if recency.loc[cluster_id] == recency.max() and recency.max() > median_recency * 1.2:
            return "Less-Recently Active Users"
        if recency.loc[cluster_id] == recency.min() and recency.min() < median_recency * 0.7:
            return "Recently Active Users"

    return f"Behavioral Segment {cluster_id}"


cluster_names = {cluster_id: get_cluster_name(cluster_id) for cluster_id in cluster_ids}


def business_action(cluster_id, profile, overall):
    """Describe measurable relative traits and suggest a practical next action."""
    deviations = profile - overall
    high = deviations.sort_values(ascending=False)
    low = deviations.sort_values()
    high_feature = high.index[0]
    low_feature = low.index[0]

    if "days_since_last_login" in profile.index and profile["days_since_last_login"] > overall["days_since_last_login"]:
        action = "Test a timely return campaign and monitor reactivation."
    elif "crash_events_last_30_days" in profile.index and profile["crash_events_last_30_days"] > overall["crash_events_last_30_days"]:
        action = "Prioritize reliability follow-up and track whether crashes decline."
    elif any(term in high_feature.lower() for term in ("session", "engagement", "active", "click", "view", "search", "download", "share")):
        action = "Test relevant premium or feature-discovery offers and measure conversion."
    elif any(term in low_feature.lower() for term in ("session", "engagement", "active", "click", "view", "search", "download", "share")):
        action = "Test a guided onboarding or feature-discovery message and measure lift."
    else:
        action = "Run a small, measurable campaign tailored to this segment's profile."
    return (
        f"Above-average {high_feature.replace('_', ' ')}; below-average "
        f"{low_feature.replace('_', ' ')}. {action}"
    )


# -----------------------------------------------------------------------------
# Dashboard
# -----------------------------------------------------------------------------
st.title("📊 App User Behavior Segmentation")
st.caption("Customer Behaviour Analytics Using Unsupervised Machine Learning")
section_options = [
    "1. Segmentation Summary",
    "2. Cluster Profiles",
    "3. PCA Visualization",
    "4. Customer Lookup",
    "5. Business Insights",
    "6. New User Prediction",
]
selected_section = st.sidebar.radio("Navigate dashboard", section_options)
st.sidebar.caption("Choose a result to explore its controls and details.")
st.divider()

if selected_section == "1. Segmentation Summary":
    st.header("1. Successful User Segmentation")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Users Analysed", f"{len(df):,}")
    col2.metric("Behavioral Clusters", len(cluster_ids))
    col3.metric("Learning Approach", "Unsupervised")
    st.dataframe(
        pd.DataFrame({"Cluster": [f"{c} — {cluster_names[c]}" for c in cluster_counts.index], "Users": cluster_counts.values,
                      "Share": [f"{cluster_percent.loc[c]:.2f}%" for c in cluster_counts.index]}),
        hide_index=True, use_container_width=True,
    )
    st.divider()

if selected_section == "2. Cluster Profiles":
    st.header("2. Identified User Clusters")
    st.write("User counts and shares below are calculated from the saved model's predictions.")
    metric_cols = st.columns(len(cluster_ids))
    for cluster_id, col in zip(cluster_ids, metric_cols):
        with col:
            col.subheader(f"{cluster_names[cluster_id]}")
            col.caption(f"Model cluster {cluster_id}")
            col.metric("Users", f"{int(cluster_counts.loc[cluster_id]):,}")
            col.caption(f"{cluster_percent.loc[cluster_id]:.2f}% of users")
    chart_clusters = st.multiselect(
        "Choose segments to compare",
        cluster_ids,
        default=cluster_ids,
        format_func=lambda cluster_id: f"{cluster_names[cluster_id]} (Cluster {cluster_id})",
        key="profile_chart_clusters",
    )
    chart_metric = st.radio(
        "Compare by",
        ["Customers", "Share of users (%)"],
        horizontal=True,
        key="profile_chart_metric",
    )
    chart_values = cluster_counts if chart_metric == "Customers" else cluster_percent
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(
        [cluster_names[c] for c in chart_clusters],
        [chart_values.loc[c] for c in chart_clusters],
        color="#3977a8",
    )
    ax.set(title=f"Segment Distribution by {chart_metric}", xlabel="Behavioral segment", ylabel=chart_metric)
    ax.tick_params(axis="x", labelrotation=18)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)
    st.divider()

if selected_section == "3. PCA Visualization":
    st.header("3. Clear Behavioral Separation")
    st.write("PCA projects the scaled clustering features into two dimensions for visualization. The projection does not imply that clusters are strongly separated.")
    pca_clusters = st.multiselect(
        "Show segments",
        cluster_ids,
        default=cluster_ids,
        format_func=lambda cluster_id: f"{cluster_names[cluster_id]} (Cluster {cluster_id})",
        key="pca_clusters",
    )
    max_sample = max(100, min(5000, int(df["cluster"].value_counts().min())))
    points_per_cluster = st.slider(
        "Points to display per selected segment",
        min_value=100,
        max_value=max_sample,
        value=min(1000, max_sample),
        step=100,
        key="pca_sample_size",
    )
    # Plot a representative sample so users can inspect overlap without drawing every row.
    pca_sample = df.loc[df["cluster"].isin(pca_clusters)].groupby("cluster", group_keys=False).sample(
        n=min(points_per_cluster, int(df.loc[df["cluster"].isin(pca_clusters), "cluster"].value_counts().min())),
        random_state=42,
    ) if pca_clusters else df.iloc[0:0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for cluster_id in cluster_ids:
        points = pca_sample.loc[pca_sample["cluster"] == cluster_id]
        ax.scatter(points["PCA1"], points["PCA2"], s=7, alpha=0.45, label=f"{cluster_names[cluster_id]} (Cluster {cluster_id})")
    ax.set(title="PCA Projection of User Clusters", xlabel="Principal Component 1", ylabel="Principal Component 2")
    if pca_clusters:
        ax.legend(title="Predicted cluster", markerscale=1.5)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)
    st.caption(f"Showing {len(pca_sample):,} sampled users. The first two components explain {pca_variance.sum() * 100:.1f}% of variance (PC1 {pca_variance[0] * 100:.1f}%, PC2 {pca_variance[1] * 100:.1f}%). The notebook reported a silhouette score of 0.0653 for K=4, indicating weak separation.")
    st.divider()

if selected_section == "4. Customer Lookup":
    st.header("4. Customer-Level Identification")
    id_column = next((name for name in ("user_id", "User_ID", "customer_id", "CustomerID") if name in df.columns), None)
    if id_column is None:
        st.info("No customer ID column was found; the CSV row number is shown as the customer reference.")
        customer_df = df.copy()
        customer_df.insert(0, "customer_row", np.arange(1, len(df) + 1))
        id_column = "customer_row"
    else:
        customer_df = df.copy()

    selected_cluster = st.selectbox(
        "Filter customers by cluster", cluster_ids,
        format_func=lambda cluster_id: f"{cluster_names[cluster_id]} (Cluster {cluster_id})",
        key="customer_cluster_filter",
    )
    filtered_customers = customer_df.loc[customer_df["cluster"] == selected_cluster]
    search = st.text_input("Find a customer by ID", key="customer_id_search").strip()
    if search:
        filtered_customers = filtered_customers.loc[filtered_customers[id_column].astype(str).str.contains(search, case=False, na=False)]
    st.caption(f"Showing {len(filtered_customers):,} customers in {cluster_names[selected_cluster]} (Cluster {selected_cluster}).")
    display_columns = [id_column, "cluster"] + [name for name in feature_names if name in customer_df.columns]
    default_columns = [id_column, "cluster"] + [name for name in feature_names[:4] if name in customer_df.columns]
    visible_columns = st.multiselect(
        "Columns to display",
        display_columns,
        default=default_columns,
        key="customer_table_columns",
    )
    row_limit = st.select_slider(
        "Rows to show",
        options=[10, 25, 50, 100, 250, 500],
        value=50,
        key="customer_table_row_limit",
    )
    st.dataframe(filtered_customers[visible_columns].head(row_limit), use_container_width=True, hide_index=True)
    st.download_button("Download filtered customer list", filtered_customers[display_columns].to_csv(index=False),
                       file_name=f"cluster_{selected_cluster}_customers.csv", mime="text/csv")
    st.divider()

if selected_section == "5. Business Insights":
    st.header("5. Business-Actionable Insights")
    st.write("Profiles compare each cluster's average feature values with the full customer base. Recommendations are hypotheses to test, not causal conclusions.")
    insight_rows = []
    for cluster_id in cluster_ids:
        insight_rows.append({
            "Cluster": cluster_id,
            "Segment Name": cluster_names[cluster_id],
            "Customers": int(cluster_counts.loc[cluster_id]),
            "Share": f"{cluster_percent.loc[cluster_id]:.2f}%",
            "Measured profile and suggested action": business_action(cluster_id, profile.loc[cluster_id], overall),
        })
    st.dataframe(pd.DataFrame(insight_rows), use_container_width=True, hide_index=True)
    focus_cluster = st.selectbox(
        "Explore a segment profile",
        cluster_ids,
        format_func=lambda cluster_id: f"{cluster_names[cluster_id]} (Cluster {cluster_id})",
        key="insight_focus_cluster",
    )
    focus_profile = profile.loc[focus_cluster]
    focus_col1, focus_col2 = st.columns(2)
    focus_col1.metric("Customers in segment", f"{int(cluster_counts.loc[focus_cluster]):,}")
    focus_col2.metric("Share of users", f"{cluster_percent.loc[focus_cluster]:.2f}%")
    st.info(business_action(focus_cluster, focus_profile, overall))
    selected_features = st.multiselect(
        "Features to compare in the profile chart",
        feature_names,
        default=feature_names,
        key="insight_features",
    )
    heat_col, pie_col = st.columns([2, 1])
    fig, ax = plt.subplots(figsize=(7, max(3.5, 0.38 * max(1, len(selected_features)))))
    heat = (profile[selected_features] - overall[selected_features]).T if selected_features else pd.DataFrame()
    if selected_features:
        scale = heat.abs().to_numpy().max()
        image = ax.imshow(heat.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-scale if scale else -1, vmax=scale if scale else 1)
        ax.set_yticks(range(len(selected_features)), [name.replace("_", " ") for name in selected_features])
        fig.colorbar(image, ax=ax, label="Difference from overall mean")
    else:
        ax.text(0.5, 0.5, "Select at least one feature", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_xticks(range(len(cluster_ids)), [cluster_names[c] for c in cluster_ids], rotation=15, ha="right")
    ax.set_title("Cluster Average vs Overall Average (original feature units)")
    fig.tight_layout()
    with heat_col:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.pie(cluster_counts.values, labels=[cluster_names[c] for c in cluster_counts.index], autopct="%1.1f%%", startangle=90, textprops={"fontsize": 9})
    ax.set_title("Customer Share by Segment", fontsize=12)
    fig.tight_layout()
    with pie_col:
        st.pyplot(fig, use_container_width=False)
    plt.close(fig)
    st.divider()

if selected_section == "6. New User Prediction":
    st.header("6. Scalable and Real-World Ready Outcome")
    st.subheader("Predict a Cluster for a New App User")
    st.write("Enter a new user's behavioral information.")
    feature_labels = {
        "sessions_per_week": "Sessions Per Week",
        "avg_session_duration_min": "Average Session Duration (Minutes)",
        "engagement_score": "Engagement Score",
        "daily_active_minutes": "Daily Active Minutes",
        "feature_clicks_per_session": "Feature Clicks Per Session",
        "notifications_opened_per_week": "Notifications Opened Per Week",
        "in_app_search_count": "In-App Search Count",
        "pages_viewed_per_session": "Pages Viewed Per Session",
        "content_downloads": "Content Downloads",
        "social_shares": "Social Shares",
        "days_since_last_login": "Days Since Last Login",
        "crash_events_last_30_days": "Crash Events in Last 30 Days",
    }

    with st.form("user_prediction_form"):
        st.subheader("User Behaviour Information")
        input_values = {}
        columns = st.columns(3)
        for index, feature in enumerate(feature_names):
            with columns[index % 3]:
                input_values[feature] = st.number_input(
                    feature_labels.get(feature, feature.replace("_", " ").title()),
                    min_value=0.0, value=0.0, step=1.0, format="%.2f", key=f"input_{feature}",
                )
        predict_button = st.form_submit_button("Predict User Cluster", use_container_width=True)

    if predict_button:
        try:
            input_df = pd.DataFrame([input_values], columns=feature_names)
            scaled_input = scaler.transform(input_df)
            predicted_cluster = int(kmeans_model.predict(scaled_input)[0])
            st.success(f"Prediction successful! This user belongs to {cluster_names.get(predicted_cluster, f'Cluster {predicted_cluster}')} (Cluster {predicted_cluster}).")
            st.metric("Predicted User Segment", cluster_names.get(predicted_cluster, f"Cluster {predicted_cluster}"))
            st.write("Submitted User Information")
            st.dataframe(input_df, use_container_width=True)
        except Exception as exc:
            st.error(f"Cluster prediction failed: {exc}")
