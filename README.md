Heart Disease Prediction Project

This project predicts the likelihood of heart disease using ML on the UCI Heart Disease dataset.

Live
- Streamlit Cloud: <https://heart-disease-app-lpki4wtudsbdvp3bvq5vug.streamlit.app/>
- Ngrok (temporary): <https://22478af9a65f.ngrok-free.app/>  
  **Note:** On first open, click “Visit Site”.

Project Structure
07_heart_disease_app.py # Streamlit app
├── final_model.pkl # Trained model
├── cleaned_heart.csv # (optional) cleaned data for charts
├── requirements.txt # Dependencies
└── README.md

 How to Run Locally
pip install -r requirements.txt
streamlit run 07_heart_disease_app.py

ngrok config add-authtoken YOUR_AUTHTOKEN_HERE
streamlit run 07_heart_disease_app.py
# in a new terminal:
ngrok http 8501

UCI Heart Disease: https://archive.ics.uci.edu/ml/datasets/heart+Disease

 Author
Name: <MARIAM NABIL AWAD>

GitHub: https://github.com/<mariamnabil06>







