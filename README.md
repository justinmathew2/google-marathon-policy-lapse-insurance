# AI-Powered Insurance Policy Lapse Predictor

## Project Overview

This project aims to predict the risk of insurance policy lapsing using a machine learning model deployed on Google Cloud Run. The solution provides both a user-friendly static web frontend and a conversational chatbot powered by Dialogflow for real-time risk prediction with explanations. All requests and responses are logged in Firestore for analytics and traceability.

The project was developed as part of the Google Cloud Build and Blog Marathon to showcase cloud-native AI applications with explainability.

---

## Architecture

The system consists of the following components:

- **Frontend:** Static web application where users enter insurance details, view predictions, and explanations.
- **Dialogflow Chatbot:** Provides an interactive conversational interface integrated into the frontend.
- **Cloud Run ML API:** Hosts the machine learning model which processes inputs and returns lapse risk predictions with SHAP explainability.
- **Cloud Run Webhook:** Bridges Dialogflow chatbot inputs to the ML API and returns results.
- **Firestore Database:** Stores prediction requests and responses for auditing and further analysis.

The architecture diagram (`policy-lapse-architecture-diagram.jpg`) visually depicts the interaction between these components.

---

## Prerequisites

- Google Cloud Platform account with Cloud Run and Firestore enabled.
- Dialogflow agent created and integrated with webhook.
- Python (3.x) environment for backend API and webhook.
- Basic web technologies knowledge for frontend setup.

---

## Folder Structure
- frontend/: Static website files.
- backend/: Prediction API and Dockerfile.
- chatbot-webhook/: Dialogflow webhook backend and dependencies.

## Demo
Frontend & Chatbot are hosted via GitHub Pages and Cloud Run.

---

## How To Run Locally

1. **Frontend:**  
Serve the static frontend folder using a simple HTTP server:  
cd frontend
python3 -m http.server 8080
Then open `http://localhost:8080` in your browser.

2. **Backend API and Webhook:**  
Set up Python environment, install requirements, and run the Flask services locally.  
Example:  
cd backend
pip install -r requirements.txt
python app.py


3. **Chatbot Webhook**

Setup webhook similarly:
cd chatbot-webhook
pip install -r requirements.txt
python webhook.py


Update `index.html` or webhook config as needed to point to local URLs.

---

## Deployment

- Deploy `backend` and `chatbot-webhook` services to Google Cloud Run using provided Dockerfiles.
- Host `frontend` on GitHub Pages, Netlify, or other static hosting services.
- Integrate Dialogflow chatbot with the webhook Cloud Run URL.
- Firestore logs prediction data for analytics.

---

## Live Demo

- Frontend URL: https://justinmathew2.github.io/google-marathon-policy-lapse-insurance/policy-lapse-insurance/frontend/index.html
- Chatbot embedded on frontend page for live interaction.

---

## Future Improvements

- Expand model to other insurance products or customer segments.
- Add notification/alert mechanisms for high risk policies.
- Visualize Firestore logs via analytics dashboards.
- Adapt solution for banking, telecom, retail, or other risk prediction applications.

---

## Contact

For questions, feedback, or collaboration opportunities, please reach out to me.

---

Thank you for exploring this project!



