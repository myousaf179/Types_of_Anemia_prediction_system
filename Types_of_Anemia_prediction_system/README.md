# Anemia Detection and Classification System

This project detects and classifies anemia using machine learning.  
It includes a dataset, training notebook, saved model, and a simple web demo for prediction.

## Project files
* anemi.xlsx  
  Dataset used for training and testing  

* anemia_disease_dataset.ipynb  
  Notebook containing preprocessing, training, and evaluation  

* best_model.joblib  
  Saved trained model  

* app.py  
  Python application that loads the model and performs prediction  

* index.html  
  Front end interface for prediction  

* Anemia Detection and Classification System.mp4  
  Project demo video  

## Installation
1. Clone the repository.
2. Create a virtual environment  
   python -m venv venv  
3. Activate the environment  
   Windows: venv\Scripts\activate  
   Linux or Mac: source venv/bin/activate  
4. Install required libraries  
   pip install -r requirements.txt

## Run the project
Run the web application:

python app.py

Open the browser at the address shown in the terminal.

## Workflow
* Data preprocessing and model training are performed in the notebook.
* The trained model is saved using joblib.
* The web application loads the saved model and performs predictions from user input.

## Author
Muhammad Yousaf  
BS Computer Science  
Data Science and Artificial Intelligence
