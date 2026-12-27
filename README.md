# Online Shopper Purchase Prediction

This is an academic Data Science project. It predicts whether a visitor on a shopping website is likely to buy something.

## Problem Statement
Many people visit online stores, but only a few make a purchase. I used machine learning to find which visits may end in a purchase.

## Dataset
[Online Shoppers Purchasing Intention, UCI](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (CC BY 4.0)

It has 12,330 records, 17 features and 1 target (`Revenue`).

## What I Did
1. Cleaned the data and removed duplicate rows
2. Explored the data using graphs
3. Performed hypothesis testing
4. Created new features
5. Trained and tuned 5 models
6. Built a web app using Streamlit

## Results
| Model | CV F1 | Recall | ROC-AUC |
|---|---|---|---|
| **Random Forest** | **0.425** | 0.691 | **0.785** |
| SVM | 0.404 | 0.764 | 0.777 |
| Decision Tree | 0.402 | 0.654 | 0.747 |
| MLP | 0.281 | 0.238 | 0.738 |
| KNN | 0.248 | 0.230 | 0.650 |

I selected **Random Forest** because it had the best CV F1 score.

## How to Run
```
pip install -r requirements.txt
pytest -q
streamlit run app/app.py
```

## What I Learned
- Accuracy is not enough for imbalanced data.
- Some features can leak the answer, so I removed `PageValues`.
- How to build a simple app for a machine learning model.

## Limitations
The data is imbalanced and covers only one year. The precision is low (0.306).

**Author:** Sidharth Kumar yadav