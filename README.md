# AI-Powered Intrusion Detection System

A machine learning-based network intrusion detection system built to identify potentially malicious network activity and distinguish it from benign traffic.

The project uses a **Random Forest classifier** trained on network traffic data from the CIC dataset. It includes a Flask web application that allows users to upload CSV files and view prediction results.

## Project Overview

Network intrusion detection plays an important role in cybersecurity. This project explores how machine learning can help analyse network traffic and identify suspicious activity.

The trained model processes uploaded network traffic data and classifies records based on their predicted labels.

## Features

- Machine learning-based network traffic classification
- Random Forest classification model
- Flask-based web interface
- CSV file upload for network traffic analysis
- Prediction results with confidence scores
- Data preprocessing and feature scaling

## Technologies Used

- **Python**
- **Flask**
- **Scikit-learn**
- **Pandas**
- **NumPy**
- **Joblib**
- **HTML and CSS**

## Machine Learning

The system uses a Random Forest classifier trained on network traffic data from the CIC dataset.

The training process includes:

1. Loading and combining network traffic datasets.
2. Cleaning and preprocessing the data.
3. Encoding target labels.
4. Scaling numerical features.
5. Training the Random Forest model.
6. Saving the trained model and preprocessing files for use in the Flask application.

## Project Structure

```text
Intrustion_detection_system-IDS/
│
├── app.py
├── model.py
├── features.pkl
├── model.pkl
├── label_encoder.pkl
├── scaler.pkl
├── templates/
├── static/
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.x
- pip

### Installation

1. Clone the repository:

```bash
git clone https://github.com/hamdan-dev007/Intrustion_detection_system-IDS.git
```

2. Navigate to the project directory:

```bash
cd Intrustion_detection_system-IDS
```

3. Install the required dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Run the Application

Start the Flask application:

```bash
python app.py
```

Open the local address displayed in your terminal in a web browser.

## Dataset

The model was developed using network traffic data from the CIC dataset.

The dataset is used for training and evaluating the machine learning model.

## Learning Outcomes

Through this project, I gained practical experience with:

- Applying machine learning to a cybersecurity problem.
- Working with network traffic datasets.
- Data preprocessing and feature engineering.
- Training and using a Random Forest classifier.
- Building a web interface with Flask.
- Integrating a trained machine learning model into a web application.

## Future Improvements

- Explore additional machine learning algorithms.
- Improve model evaluation and performance.
- Expand the range of network attacks that can be detected.
- Enhance the visualisation of prediction results.

---

**Developed by Hamdan**  
[GitHub](https://github.com/hamdan-dev007) · [LinkedIn](https://www.linkedin.com/in/mohammad-hamdan-gada-4579b2335)
