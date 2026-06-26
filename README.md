# **ML Fraud Detection Pipeline 🕵️‍♂️**

An end-to-end Machine Learning pipeline that detects fraudulent credit card transactions in real-time. This project demonstrates foundational understanding of linear algebra in ML by implementing Principal Component Analysis (PCA) mathematically from scratch using pure NumPy, rather than relying solely on high-level library abstractions.

## **🧠 Architecture & Methodology**

1. **Synthetic Data Generation:** Simulates realistic financial transaction data across 5 dimensions (Amount, Distance, Time, Declines, Risk Score) using Gaussian distributions.
2. **Custom Dimensionality Reduction (PCA):**
   - Standardizes the 5D feature space.
   - Computes the Covariance Matrix.
   - Performs Eigendecomposition to extract Eigenvalues and Eigenvectors.
   - Projects the data onto a 3D subspace, minimizing information loss while optimizing for computational speed.
3. **Classification Engine:** Utilizes a Random Forest Classifier trained on the PCA-reduced matrix to predict binary fraud outcomes.
4. **Interactive Dashboard:** Built with Streamlit to allow real-time parameter tweaking and instant inference visibility.

## **🚀 Quick Start**

### **Prerequisites**
- python3 and pip

### **1. Install Dependencies**
```
pip install streamlit numpy pandas scikit-learn
```
2. Run the Application
```
streamlit run fraud_pipeline.py
```
This will automatically launch the interactive web dashboard in your default browser at http://localhost:8501.

💡 How It Works
1. Adjust the sliders in the sidebar (e.g., crank the transaction amount to $800, change the time to 3:00 AM, and increase the distance from home).
2. The pipeline instantly standardizes your new input.
3. The input is mathematically projected using the exact Eigenvector matrix calculated during training.
4. The Random Forest evaluates the reduced data and updates the UI with the probability of fraud.
