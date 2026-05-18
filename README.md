# Product Grouping Segmentation (Budget vs Premium)

## 📌 Project Overview
This project uses Machine Learning (K-Means Clustering) to segment e-commerce customers into **Budget** and **Premium** categories based on their purchasing behavior.

---

## 📊 Problem Statement
To group customers based on spending patterns so that businesses can target them with better marketing strategies.

---

## 📂 Dataset
- Source: Kaggle Online Retail Dataset
- Features used:
  - Quantity
  - UnitPrice
  - TotalPrice (engineered feature)

---

## ⚙️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly

---

## 🧠 Machine Learning Model
- Algorithm: K-Means Clustering
- Type: Unsupervised Learning
- Output: 2 clusters → Budget & Premium

---

## 🚀 Features
- Data preprocessing & cleaning
- Customer segmentation
- Interactive dashboard using Streamlit
- Real-time prediction (user input)
- Visual analytics (charts & graphs)
- Filter-based customer view

---

## 📈 How to Run

```bash
pip install -r requirements.txt
streamlit run app.py