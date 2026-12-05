# 📊 App User Behavior Segmentation

### Customer Behaviour Analytics Using Unsupervised Machine Learning

## 📌 Project Overview

This project uses **Unsupervised Machine Learning (K-Means Clustering)** to analyze and segment 50,000 app users based on their behavioral patterns, engagement, session activity, and app interactions.

The goal is to identify different groups of users and generate actionable insights that can help businesses improve customer engagement, retention, and user experience.

An interactive **Streamlit dashboard** is also developed to visualize user segments and predict the cluster of new app users.

## 🎯 Project Objectives

- Analyze app user behavior and engagement patterns.
- Perform data cleaning and preprocessing.
- Identify optimal clusters using K-Means.
- Evaluate clustering performance.
- Visualize customer segments using PCA.
- Identify individual users and their assigned clusters.
- Generate actionable business insights.
- Predict the cluster of a new app user.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib
- Streamlit

## 📂 Project Structure

```text
App User Behavior Segmentation/
│
├── dataset/
│   └── app_user_behavior_cleaned.csv
│
├── Model/
│   ├── app_user_behavior_kmeans.pkl
│   └── app_user_behavior_scaler.pkl
│
├── app_user_1_refined.ipynb
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Project Workflow

1. **Data Collection:** Obtained app user behavior data containing 50,000 records.
2. **Data Understanding:** Explored dataset structure, features, and data distributions.
3. **Data Cleaning & Preprocessing:** Handled missing values, inconsistencies, and prepared the dataset.
4. **Feature Selection:** Selected 12 numerical behavioral features for clustering.
5. **Feature Scaling:** Applied StandardScaler to normalize the selected features.
6. **Clustering Model Selection:** Evaluated K-Means clustering and selected four clusters for further analysis.
7. **Model Training:** Trained the K-Means model and assigned users to behavioral groups.
8. **Cluster Evaluation:** Evaluated clustering performance using Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index.
9. **User Identification & Profiling:** Extracted user IDs and analyzed cluster membership.
10. **Streamlit Dashboard:** Developed an interactive dashboard for visualizing segments and predicting clusters for new users.

## 🧠 Machine Learning Approach

**Algorithm:** K-Means Clustering

**Learning Type:** Unsupervised Learning

**Number of Clusters:** 4

The model uses 12 behavioral features:

- Sessions per week
- Average session duration
- Engagement score
- Daily active minutes
- Feature clicks per session
- Notifications opened per week
- In-app search count
- Pages viewed per session
- Content downloads
- Social shares
- Days since last login
- Crash events in the last 30 days

## 📈 Model Evaluation

The selected four-cluster model produced the following evaluation results:

| Metric | Score |
|---|---:|
| Silhouette Score | 0.0653 |
| Davies-Bouldin Index | 3.0817 |
| Calinski-Harabasz Index | 2852.08 |

The evaluation indicates weak cluster separation. The four-cluster solution is used for exploratory behavioral segmentation, and the results should be interpreted with this limitation in mind.

## 📊 Streamlit Dashboard

The interactive dashboard provides:

- Overview of successful user segmentation.
- Distribution of users across four clusters.
- PCA-based behavioral visualization.
- Customer-level cluster identification.
- Business-actionable insights.
- New app user cluster prediction.

## 🚀 Run the Project Locally

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project directory**

```bash
cd app-user-behavior-segmentation
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Launch the Streamlit dashboard**

```bash
streamlit run app.py
```

## 💡 Business Applications

The identified behavioral segments can support:

- **Marketing:** Personalized campaigns based on user behavior.
- **Customer Retention:** Identifying users who may need re-engagement.
- **Customer Loyalty:** Developing targeted loyalty programs.
- **Product Improvement:** Improving feature discovery and user experience.

## 🔮 Future Improvements

- Improve cluster separation and model performance.
- Explore alternative clustering algorithms.
- Develop more detailed behavioral personas.
- Enhance interactive dashboard visualizations.
- Integrate real-time user behavior data.

## 👨‍💻 Author

**Azeem Basha**

Data Science | Machine Learning | Python | Data Analytics

---

⭐ If you find this project interesting, feel free to explore the repository!
