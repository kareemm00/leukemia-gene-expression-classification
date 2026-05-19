import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

from xgboost import XGBClassifier


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Leukemia Gene Expression Classifier",
    page_icon="🧬",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #0F172A;
        color: white;
    }

    .stApp {
        background: linear-gradient(135deg, #0F172A 0%, #111827 50%, #0B1120 100%);
    }

    h1, h2, h3 {
        color: #E5E7EB;
    }

    .big-title {
        font-size: 42px;
        font-weight: 800;
        color: #F8FAFC;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #CBD5E1;
        margin-bottom: 25px;
    }

    .info-card {
        background-color: #1E293B;
        padding: 22px;
        border-radius: 18px;
        border: 1px solid #334155;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.25);
        margin-bottom: 15px;
    }

    .metric-card {
        background-color: #111827;
        padding: 20px;
        border-radius: 18px;
        border: 1px solid #334155;
        text-align: center;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.25);
    }

    .metric-title {
        font-size: 14px;
        color: #94A3B8;
    }

    .metric-value {
        font-size: 28px;
        font-weight: 800;
        color: #38BDF8;
    }

    .success-box {
        background-color: #052E2B;
        border: 1px solid #14B8A6;
        padding: 18px;
        border-radius: 16px;
        color: #CCFBF1;
        font-size: 18px;
        font-weight: 700;
    }

    .warning-box {
        background-color: #451A03;
        border: 1px solid #F97316;
        padding: 18px;
        border-radius: 16px;
        color: #FFEDD5;
        font-size: 16px;
    }

    .section-note {
        color: #CBD5E1;
        font-size: 15px;
        line-height: 1.6;
    }

    div[data-testid="stMetricValue"] {
        color: #38BDF8;
    }

    div[data-testid="stSidebar"] {
        background-color: #020617;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #1E293B;
        border-radius: 12px;
        padding: 12px 18px;
        color: #E5E7EB;
    }

    .stTabs [aria-selected="true"] {
        background-color: #0EA5E9;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown('<div class="big-title">🧬 Leukemia Gene Expression Classification System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">A bioinformatics project using PCA, t-SNE, gene selection, heatmaps, and machine learning to classify ALL vs AML leukemia samples.</div>',
    unsafe_allow_html=True
)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():
    train_raw = pd.read_csv(
        "https://raw.githubusercontent.com/tkhan11/Gene-Expression-Classification/master/data_set_ALL_AML_train.csv"
    )

    test_raw = pd.read_csv(
        "https://raw.githubusercontent.com/tkhan11/Gene-Expression-Classification/master/data_set_ALL_AML_independent.csv"
    )

    labels = pd.read_csv(
        "https://raw.githubusercontent.com/tkhan11/Gene-Expression-Classification/master/actual.csv"
    )

    return train_raw, test_raw, labels


def clean_gene_expression(df):
    gene_names = df["Gene Accession Number"].astype(str).values

    data = df.drop(["Gene Description", "Gene Accession Number"], axis=1)

    data = data[[col for col in data.columns if "call" not in col.lower()]]

    data = data.T
    data.columns = gene_names

    data = data.apply(pd.to_numeric, errors="coerce")
    data = data.fillna(data.median())

    data.index = data.index.astype(int)

    return data


with st.spinner("Loading gene expression dataset..."):
    train_raw, test_raw, labels = load_data()

X_train = clean_gene_expression(train_raw)
X_test = clean_gene_expression(test_raw)

labels = labels.rename(columns={"patient": "sample", "cancer": "label"})

y_train = labels[
    labels["sample"].isin(X_train.index)
].set_index("sample").loc[X_train.index]["label"]

y_test = labels[
    labels["sample"].isin(X_test.index)
].set_index("sample").loc[X_test.index]["label"]


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🧭 Control Panel")

page = st.sidebar.radio(
    "Go to section",
    [
        "🏠 Overview",
        "📊 Visual Analysis",
        "🤖 Model Training",
        "🧬 Gene Analysis",
        "🧪 Patient Prediction",
        "📘 Interpretation"
    ]
)

st.sidebar.markdown("---")

k_genes = st.sidebar.number_input(
    "Number of selected genes",
    min_value=50,
    max_value=500,
    value=200,
    step=50
)

model_choice = st.sidebar.radio(
    "Choose model",
    ["XGBoost", "Random Forest", "SVM Linear", "Logistic Regression"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Tip: Try different models and selected-gene numbers to compare accuracy."
)


# ============================================================
# PREPROCESSING
# ============================================================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

selector = SelectKBest(score_func=f_classif, k=k_genes)
selector.fit(X_train, y_train)

X_train_selected = selector.transform(X_train)
X_test_selected = selector.transform(X_test)

gene_scores = pd.DataFrame({
    "Gene Accession Number": X_train.columns,
    "ANOVA F-score": selector.scores_
}).sort_values("ANOVA F-score", ascending=False)

top_20_genes = gene_scores.head(20)

encoder = LabelEncoder()
y_train_encoded = encoder.fit_transform(y_train)
y_test_encoded = encoder.transform(y_test)


# ============================================================
# MODEL TRAINING FUNCTION
# ============================================================

@st.cache_resource
def train_selected_model(model_choice, k_genes):
    selector_local = SelectKBest(score_func=f_classif, k=k_genes)
    selector_local.fit(X_train, y_train)

    X_train_sel = selector_local.transform(X_train)
    X_test_sel = selector_local.transform(X_test)

    encoder_local = LabelEncoder()
    y_train_enc = encoder_local.fit_transform(y_train)

    if model_choice == "XGBoost":
        model = XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42
        )
        model.fit(X_train_sel, y_train_enc)
        pred_encoded = model.predict(X_test_sel)
        pred = encoder_local.inverse_transform(pred_encoded)

    elif model_choice == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=500,
            max_depth=5,
            random_state=42
        )
        model.fit(X_train_sel, y_train)
        pred = model.predict(X_test_sel)

    elif model_choice == "SVM Linear":
        model = SVC(
            kernel="linear",
            probability=True,
            random_state=42
        )
        model.fit(X_train_sel, y_train)
        pred = model.predict(X_test_sel)

    else:
        model = LogisticRegression(
            max_iter=5000,
            random_state=42
        )
        model.fit(X_train_sel, y_train)
        pred = model.predict(X_test_sel)

    return model, selector_local, encoder_local, pred


model, trained_selector, trained_encoder, pred = train_selected_model(model_choice, k_genes)
accuracy = accuracy_score(y_test, pred)


# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "🏠 Overview":

    st.header("🏠 Project Overview")

    st.markdown(
        """
        <div class="info-card">
        <h3>Project Purpose</h3>
        <p class="section-note">
        This project analyzes leukemia gene expression data and classifies samples into
        <b>ALL (Acute Lymphoblastic Leukemia)</b> and
        <b>AML (Acute Myeloid Leukemia)</b>.
        It is a real bioinformatics project because each feature represents a gene expression value.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-title">Training Samples</div>
        <div class="metric-value">{X_train.shape[0]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-title">Testing Samples</div>
        <div class="metric-value">{X_test.shape[0]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-title">Genes / Features</div>
        <div class="metric-value">{X_train.shape[1]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
        <div class="metric-title">Current Accuracy</div>
        <div class="metric-value">{accuracy:.2%}</div>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("Class Distribution")

    c1, c2 = st.columns(2)

    train_counts = y_train.value_counts().reset_index()
    train_counts.columns = ["Class", "Count"]

    test_counts = y_test.value_counts().reset_index()
    test_counts.columns = ["Class", "Count"]

    with c1:
        st.write("Training Set")
        st.table(train_counts)

    with c2:
        st.write("Testing Set")
        st.table(test_counts)

    st.subheader("System Pipeline")

    st.markdown(
        """
        <div class="info-card">
        <b>Dataset Loading</b> → <b>Preprocessing</b> → <b>Scaling</b> →
        <b>PCA/t-SNE Visualization</b> → <b>Gene Selection</b> →
        <b>Machine Learning</b> → <b>Prediction</b> → <b>Biological Interpretation</b>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# VISUAL ANALYSIS PAGE
# ============================================================

elif page == "📊 Visual Analysis":

    st.header("📊 Visual Analysis")

    tab1, tab2 = st.tabs(["PCA Visualization", "t-SNE Visualization"])

    with tab1:
        st.subheader("PCA Visualization")

        pca = PCA(n_components=2, random_state=42)
        pca_result = pca.fit_transform(X_train_scaled)

        pca_df = pd.DataFrame({
            "PC1": pca_result[:, 0],
            "PC2": pca_result[:, 1],
            "Label": y_train.values
        })

        fig, ax = plt.subplots(figsize=(9, 6))
        sns.scatterplot(
            data=pca_df,
            x="PC1",
            y="PC2",
            hue="Label",
            s=120,
            ax=ax
        )

        ax.set_title("PCA Visualization of ALL vs AML", fontsize=15, fontweight="bold")
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.grid(True, alpha=0.3)

        st.pyplot(fig)

        st.markdown(
            f"""
            <div class="info-card">
            <b>PC1 variance:</b> {pca.explained_variance_ratio_[0]:.4f}<br>
            <b>PC2 variance:</b> {pca.explained_variance_ratio_[1]:.4f}<br>
            <b>Total variance kept:</b> {np.sum(pca.explained_variance_ratio_):.4f}
            </div>
            """,
            unsafe_allow_html=True
        )

    with tab2:
        st.subheader("t-SNE Visualization")

        tsne = TSNE(
            n_components=2,
            random_state=42,
            perplexity=10,
            learning_rate="auto",
            init="pca"
        )

        tsne_result = tsne.fit_transform(X_train_scaled)

        tsne_df = pd.DataFrame({
            "TSNE1": tsne_result[:, 0],
            "TSNE2": tsne_result[:, 1],
            "Label": y_train.values
        })

        fig, ax = plt.subplots(figsize=(9, 6))
        sns.scatterplot(
            data=tsne_df,
            x="TSNE1",
            y="TSNE2",
            hue="Label",
            s=120,
            ax=ax
        )

        ax.set_title("t-SNE Visualization of ALL vs AML", fontsize=15, fontweight="bold")
        ax.grid(True, alpha=0.3)

        st.pyplot(fig)

        st.markdown(
            """
            <div class="info-card">
            t-SNE is useful for showing nonlinear patterns and local clustering between samples.
            It helps us see whether ALL and AML samples form separate biological groups.
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# MODEL TRAINING PAGE
# ============================================================

elif page == "🤖 Model Training":

    st.header("🤖 Model Training and Evaluation")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Selected Model", model_choice)

    with col2:
        st.metric("Accuracy", f"{accuracy:.2%}")

    st.subheader("Classification Report")

    report = classification_report(y_test, pred, output_dict=True)
    report_df = pd.DataFrame(report).T.reset_index()
    report_df = report_df.rename(columns={"index": "Metric"})

    st.table(report_df.round(3))

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, pred, labels=sorted(y_test.unique()))

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=sorted(y_test.unique())
    )
    disp.plot(ax=ax)
    ax.set_title(f"Confusion Matrix - {model_choice}")

    st.pyplot(fig)

    st.subheader("Compare All Models")

    model_results = []

    all_models = {
        "Logistic Regression": Pipeline([
            ("select", SelectKBest(score_func=f_classif, k=k_genes)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, random_state=42))
        ]),

        "SVM Linear": Pipeline([
            ("select", SelectKBest(score_func=f_classif, k=k_genes)),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="linear", probability=True, random_state=42))
        ]),

        "Random Forest": Pipeline([
            ("select", SelectKBest(score_func=f_classif, k=k_genes)),
            ("model", RandomForestClassifier(n_estimators=500, max_depth=5, random_state=42))
        ])
    }

    for name, clf in all_models.items():
        clf.fit(X_train, y_train)
        p = clf.predict(X_test)
        model_results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, p)
        })

    xgb_pipeline = Pipeline([
        ("select", SelectKBest(score_func=f_classif, k=k_genes)),
        ("model", XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42
        ))
    ])

    xgb_pipeline.fit(X_train, y_train_encoded)
    xgb_pred_encoded = xgb_pipeline.predict(X_test)
    xgb_pred = encoder.inverse_transform(xgb_pred_encoded)

    model_results.append({
        "Model": "XGBoost",
        "Accuracy": accuracy_score(y_test, xgb_pred)
    })

    results_df = pd.DataFrame(model_results).sort_values("Accuracy", ascending=False)

    st.table(results_df.round(3))

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=results_df, x="Accuracy", y="Model", ax=ax)

    ax.set_xlim(0, 1)
    ax.set_title("Model Accuracy Comparison", fontsize=15, fontweight="bold")

    st.pyplot(fig)


# ============================================================
# GENE ANALYSIS PAGE
# ============================================================

elif page == "🧬 Gene Analysis":

    st.header("🧬 Gene Analysis")

    st.markdown(
        """
        <div class="info-card">
        Gene selection is performed using <b>ANOVA F-score</b>.
        Genes with higher scores show stronger differences between ALL and AML samples.
        These genes may be useful candidate biomarkers.
        </div>
        """,
        unsafe_allow_html=True
    )

    tab1, tab2 = st.tabs(["Top Genes", "Heatmap"])

    with tab1:
        st.subheader("Top 20 Selected Genes")

        st.table(top_20_genes.round(3))

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=top_20_genes,
            x="ANOVA F-score",
            y="Gene Accession Number",
            ax=ax
        )

        ax.set_title("Top 20 Selected Genes by ANOVA F-score", fontsize=15, fontweight="bold")
        st.pyplot(fig)

    with tab2:
        st.subheader("Heatmap of Top Genes")

        top_gene_names = top_20_genes["Gene Accession Number"].values

        heatmap_data = X_train[top_gene_names].copy()
        heatmap_data["Label"] = y_train.values
        heatmap_data = heatmap_data.sort_values("Label")

        heatmap_labels = heatmap_data["Label"]
        heatmap_values = heatmap_data.drop("Label", axis=1)

        fig, ax = plt.subplots(figsize=(14, 8))
        sns.heatmap(
            heatmap_values.T,
            cmap="viridis",
            xticklabels=heatmap_labels.values,
            yticklabels=True,
            ax=ax
        )

        ax.set_title("Heatmap of Top 20 Genes Across Leukemia Samples", fontsize=15, fontweight="bold")
        ax.set_xlabel("Samples grouped by class")
        ax.set_ylabel("Genes")

        st.pyplot(fig)


# ============================================================
# PATIENT PREDICTION PAGE
# ============================================================

elif page == "🧪 Patient Prediction":

    st.header("🧪 Patient Sample Prediction")

    st.markdown(
        """
        <div class="info-card">
        Select a patient from the independent test set.
        The system will predict whether the sample is ALL or AML using the selected model.
        </div>
        """,
        unsafe_allow_html=True
    )

    sample_number = st.radio(
        "Select a test patient sample",
        list(X_test.index),
        horizontal=True
    )

    sample_data = X_test.loc[[sample_number]]
    sample_selected = trained_selector.transform(sample_data)

    if model_choice == "XGBoost":
        sample_pred_encoded = model.predict(sample_selected)
        sample_pred = trained_encoder.inverse_transform(sample_pred_encoded)[0]

        prob = model.predict_proba(sample_selected)[0]
        prob_df = pd.DataFrame({
            "Class": trained_encoder.classes_,
            "Probability": prob
        })

    else:
        sample_pred = model.predict(sample_selected)[0]

        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(sample_selected)[0]
            prob_df = pd.DataFrame({
                "Class": model.classes_,
                "Probability": prob
            })
        else:
            prob_df = pd.DataFrame({
                "Class": ["Probability not available"],
                "Probability": [0]
            })

    real_label = y_test.loc[sample_number]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
            <div class="success-box">
            Predicted Class: {sample_pred}
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div class="warning-box">
            Real Class: {real_label}
            </div>
            """,
            unsafe_allow_html=True
        )

    st.subheader("Prediction Probabilities")

    st.table(prob_df.round(4))

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(
        data=prob_df,
        x="Class",
        y="Probability",
        ax=ax
    )

    ax.set_ylim(0, 1)
    ax.set_title("Prediction Probability", fontsize=14, fontweight="bold")

    st.pyplot(fig)


# ============================================================
# INTERPRETATION PAGE
# ============================================================

elif page == "📘 Interpretation":

    st.header("📘 Biological Interpretation")

    st.markdown(
        """
        <div class="info-card">
        <h3>Why this is a bioinformatics project</h3>
        <p class="section-note">
        The project uses gene expression data, where each column represents a gene and each row represents a patient sample.
        The goal is to discover molecular patterns that distinguish ALL and AML leukemia.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="info-card">
        <h3>Meaning of selected genes</h3>
        <p class="section-note">
        The selected genes have high ANOVA F-scores, meaning their expression differs strongly between leukemia types.
        These genes may be considered candidate biomarkers, but they still require biological validation using databases such as
        NCBI Gene, GEO, UniProt, or scientific literature.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="info-card">
        <h3>Conclusion</h3>
        <p class="section-note">
        PCA and t-SNE helped visualize sample separation, gene selection identified informative genes, and machine learning models
        classified leukemia samples into ALL or AML. This demonstrates how computational bioinformatics can support molecular disease analysis.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )
