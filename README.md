# Medical Insurance Cost Prediction using Multiple Linear Regression

## Objective

The objective of this project is to predict medical insurance charges using Multiple Linear Regression based on customer information such as age, gender, BMI, number of children, smoking status, and region.

---

## Dataset

Medical Cost Personal Insurance Dataset

https://www.kaggle.com/datasets/mirichoi0218/insurance

---

## Libraries Used

- Python
- Pandas
- Matplotlib
- Scikit-Learn

---

## Methodology

1. Load the dataset.
2. Explore the data.
3. Check missing values.
4. Encode categorical variables.
5. Split data into training and testing sets.
6. Train Multiple Linear Regression model.
7. Predict insurance charges.
8. Evaluate the model using MAE, MSE and R² Score.
9. Visualize Actual vs Predicted values.

---

## Results

Evaluation Metrics:

- Mean Absolute Error (MAE): 4186.51
- Mean Squared Error (MSE): 33635210.43
- R² Score: 0.7833

---

## Conclusion

The Multiple Linear Regression model successfully predicts insurance charges with good accuracy. Smoking status, BMI, and age are the major factors affecting insurance costs. Although the model performs well, it assumes linear relationships among variables, which limits its ability to capture complex patterns.

---

## Repository Structure

```
Medical-Insurance-Cost-Prediction
│
├── Assignment-1.py
├── README.md
├── requirements.txt
├── images
│   └── actual_vs_predicted.png
```
