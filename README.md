# Leukemia Gene Expression Classification System

A real **bioinformatics** machine learning project that analyzes leukemia gene expression data and classifies patient samples into:

- **ALL**: Acute Lymphoblastic Leukemia
- **AML**: Acute Myeloid Leukemia

The project uses gene expression values, PCA, t-SNE, ANOVA gene selection, machine learning models, and a professional Streamlit UI.

---

## Project Description

This project studies molecular gene expression patterns in leukemia patient samples. Each patient sample contains thousands of gene expression features. The system learns the differences between ALL and AML expression patterns and predicts the leukemia subtype for unseen test patients.

This is a bioinformatics project because the input data is molecular biological data: each feature represents the expression level of a gene.

---

## Dataset

The project uses a public ALL/AML leukemia gene expression dataset.

Dataset summary used in the app:

| Item | Value |
|---|---:|
| Training samples | 38 |
| Independent test samples | 34 |
| Total samples | 72 |
| Genes / features | 7129 |
| Classes | ALL and AML |

The original gene expression matrix stores genes as rows and patient samples as columns. The code transposes the dataset so that rows become patients and columns become genes, which is the format required for machine learning.

---

## Project Workflow

1. Load leukemia gene expression dataset.
2. Clean and prepare the data.
3. Remove non-numeric and unnecessary columns.
4. Transpose the matrix so rows are patients and columns are genes.
5. Standardize gene expression values.
6. Visualize samples using PCA.
7. Visualize samples using t-SNE.
8. Select important genes using ANOVA F-score.
9. Train machine learning models.
10. Compare model accuracy.
11. Predict ALL or AML for independent test patients.
12. Display all results in an interactive Streamlit UI.

---

## Methods Used

### PCA
Principal Component Analysis reduces thousands of gene expression features into two components for visualization.

### t-SNE
t-SNE is used for nonlinear visualization and helps show whether ALL and AML samples form different groups.

### Gene Selection
ANOVA F-score selects genes that show the strongest expression differences between ALL and AML.

### Machine Learning Models
The project compares:

- Logistic Regression
- Linear SVM
- Random Forest
- XGBoost

---

## Model Results

Using **200 selected genes**, the Streamlit UI showed these model results:

| Model | Accuracy |
|---|---:|
| Logistic Regression | 97.10% |
| SVM Linear | 97.10% |
| XGBoost | 94.10% |
| Random Forest | 85.30% |

The strongest models were **Logistic Regression** and **Linear SVM**. This is reasonable because gene expression datasets usually have a very large number of features and a small number of samples, where linear models often perform well.

---

## Streamlit UI Features

The app includes these sections:

- **Overview**: project purpose, dataset size, current accuracy, and class distribution
- **Visual Analysis**: PCA and t-SNE plots
- **Model Training**: selected model, accuracy, classification report, and confusion matrix
- **Gene Analysis**: top selected genes and heatmap
- **Patient Prediction**: select a test patient and predict ALL or AML
- **Interpretation**: biological explanation of the results

---

## Project Folder Structure

```text
leukemia-gene-expression-classification/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── notebooks/
│   └── Bio_Informatics_Project.ipynb
│
├── report/
│   └── BMD311_Leukemia_Gene_Expression_Project_Report.pdf
│
├── presentation/
│   └── Leukemia_Gene_Expression_Presentation.pptx
│
└── outputs/
    └── screenshots/
```

---

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/leukemia-gene-expression-classification.git
```

### 2. Enter the project folder

```bash
cd leukemia-gene-expression-classification
```

### 3. Install requirements

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

### 5. Open the app

After running the command, Streamlit will show a local URL like:

```text
http://localhost:8501
```

Open this URL in your browser.

---

## How to Run in Google Colab

Install the required libraries:

```python
!pip install pandas numpy matplotlib seaborn scikit-learn xgboost streamlit
```

Run the app with Cloudflare Tunnel:

```python
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
!chmod +x cloudflared
!streamlit run app.py --server.port 8501 --server.address 0.0.0.0 & ./cloudflared tunnel --url http://localhost:8501
```

Open the generated `trycloudflare.com` link.

---

## Important Notes

- The patient prediction page uses only independent test patients because they were not used during model training.
- The top genes are computationally selected candidate biomarkers, not clinically confirmed biomarkers.
- This project is educational and should not be used as a real medical diagnostic system.

---

## Conclusion

This project demonstrates how bioinformatics and machine learning can be used to analyze gene expression data. PCA and t-SNE help visualize molecular patterns, ANOVA F-score identifies informative genes, and machine learning models classify leukemia samples into ALL or AML. The Streamlit UI makes the workflow easy to understand, present, and interact with.
