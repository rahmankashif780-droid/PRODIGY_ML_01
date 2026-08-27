# House Price Prediction using Linear Regression

## Internship Task 1

This project implements a Linear Regression machine learning model to predict house prices based on square footage, number of bedrooms, and number of bathrooms.

## Dataset

The project uses the Ames Housing dataset.

### Features Used

- `GrLivArea` - Above-ground living area in square feet
- `BedroomAbvGr` - Number of bedrooms
- `FullBath` - Number of full bathrooms

### Target Variable

- `SalePrice` - House selling price

## Objective

The objective of this project is to build a Linear Regression model that learns the relationship between house characteristics and their selling prices.

The trained model can then be used to predict the price of a new house based on its square footage, bedrooms, and bathrooms.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Machine Learning Algorithm

Linear Regression

## Project Workflow

1. Load the house price dataset.
2. Select the required features.
3. Select `SalePrice` as the target variable.
4. Split the dataset into training and testing data.
5. Create a Linear Regression model.
6. Train the model using the training data.
7. Make predictions using the testing data.
8. Evaluate the model using MAE, RMSE, and R2 Score.
9. Predict the price of a new house using user input.
10. Visualize actual and predicted house prices.

## Model Evaluation

The model is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R2 Score

The exact evaluation results are generated when the program is run.

## How to Run the Project

### Step 1: Install required libraries

Open the terminal in VS Code and run:

```bash
pip install pandas numpy scikit-learn matplotlib


## Author

Syed Kashif Rahman