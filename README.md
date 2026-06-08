# Credit Scoring Project

A Machine Learning-based Credit Scoring System that predicts whether a customer is likely to be creditworthy based on financial and personal attributes.

## Project Structure

```text
CREDIT_SCORING_PROJECT/
│
├── data/
│   └── credit_data.csv          # Dataset used for training and testing
│
├── model/
│   ├── credit_model.pkl         # Trained machine learning model
│   └── scaler.pkl               # Saved feature scaler
│
├── venv/                        # Virtual environment (not pushed to GitHub)
│
├── app.py                       # Streamlit web application
├── main.py                      # Model training script
│
└── README.md
```

## Features

* Data preprocessing and cleaning
* Feature scaling
* Credit risk prediction using Machine Learning
* Trained model persistence using Pickle
* Interactive Streamlit user interface
* Real-time prediction for new customer data

## Dataset

The dataset used in this project is located at:

```text
data/credit_data.csv
```

It contains customer-related information used to train the credit scoring model.

## Model Files

After training, the following files are generated and stored in the `model/` directory:

* `credit_model.pkl` – Trained machine learning model
* `scaler.pkl` – Feature scaler used during preprocessing

## Installation

### Clone the Repository

```bash
git clone https://github.com/<your-username>/credit-scoring-project.git
cd credit-scoring-project
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Train the Model

Run:

```bash
python main.py
```

This script:

* Loads the dataset
* Performs preprocessing
* Trains the model
* Saves the trained model and scaler

## Run the Application

Launch the Streamlit application:

```bash
streamlit run app.py
```

After running the command, open the URL shown in the terminal (typically `http://localhost:8501`).

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Pickle

## Future Enhancements

* Multiple ML model comparison
* Hyperparameter tuning
* Model explainability (SHAP)
* Cloud deployment
* User authentication

## Author

Shivam

## License

This project is created for educational and learning purposes.
