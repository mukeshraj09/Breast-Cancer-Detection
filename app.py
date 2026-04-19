import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
import os
import json
from PIL import Image
import random
from datetime import datetime, timedelta
from geopy.geocoders import Nominatim
import pandas as pd
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

def detect_location():
    try:
        geolocator = Nominatim(user_agent="geoapiExercises")
        location = geolocator.geocode("India")  # Replace with dynamic detection via IP for accuracy
        if location:
            st.session_state["user_location"] = location.address.split(",")[-2].strip()
        else:
            st.session_state["user_location"] = "Unknown Location"
    except Exception as e:
        st.session_state["user_location"] = "Unknown Location"
        st.error(f"Error detecting location: {e}")

# def send_mail(disorders):
#     server = smtplib.SMTP_SSL('smtp.googlemail.com', 465)
#     SENDER_MAIL_ID = os.getenv("SENDER_MAIL_ID")
def send_email(email, prediction):
    """
    Sends an email with the classification result and recommendations.
    """
    try:
        # Email configuration
        sender_email = "ayushtiwari.creatorslab@gmail.com"  # Replace with your email
        sender_password = "tecx bcym vxdz dtni"        # Replace with your email password
        smtp_server = "smtp.gmail.com"           # Adjust based on your email provider
        smtp_port = 587

        # Email subject and body based on prediction
        if prediction == "Malignant":
            subject = "Urgent: Malignant Breast Cancer Detected"
            body = (
                f"Dear User,\n\n"
                f"Our analysis has classified the uploaded image as **Malignant**. "
                f"This result indicates a potentially serious condition requiring immediate medical attention.\n\n"
                f"**Recommendations:**\n"
                f"- Contact your healthcare provider immediately.\n"
                f"- Schedule a detailed examination, such as a biopsy.\n"
                f"- Follow up with a specialist to discuss potential treatment options.\n\n"
                f"Take care and act promptly to address this result.\n\n"
                f"Best regards,\n"
                f"The Breast Cancer Detection Team"
            )
        elif prediction == "Benign":
            subject = "Important: Benign Breast Condition Detected"
            body = (
                f"Dear User,\n\n"
                f"Our analysis has classified the uploaded image as **Benign**. "
                f"This result suggests a non-cancerous condition, but further monitoring is recommended.\n\n"
                f"**Recommendations:**\n"
                f"- Schedule a follow-up consultation with your doctor.\n"
                f"- Maintain regular check-ups and imaging tests as advised by your healthcare provider.\n"
                f"- Monitor any changes and report them promptly to a specialist.\n\n"
                f"Best regards,\n"
                f"The Breast Cancer Detection Team"
            )
        else:  # Normal
            subject = "Breast Cancer Detection: No Concern Detected"
            body = (
                f"Dear User,\n\n"
                f"Our analysis has classified the uploaded image as **Normal**. "
                f"This result suggests no immediate concerns.\n\n"
                f"**Recommendations:**\n"
                f"- Maintain regular health check-ups and mammograms as per your doctor's advice.\n"
                f"- Continue a healthy lifestyle to support breast health.\n\n"
                f"Best regards,\n"
                f"The Breast Cancer Detection Team"
            )

        # Construct the email
        msg = MIMEMultipart()
        msg["From"] = sender_email
        msg["To"] = email
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        # Send the email
        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(sender_email, sender_password)
            server.send_message(msg)
            st.success(f"Email sent successfully to {email}!")
    except Exception as e:
        st.error(f"Error sending email: {e}")

    
session_state = st.session_state
if "user_index" not in st.session_state:
    st.session_state["user_index"] = 0

def generate_random_datetime():
    today = datetime.now()
    random_days = random.randint(0, 6)  # Random days within the next week
    random_hours = random.randint(8, 20)  # Random working hours (8 AM to 8 PM)
    random_minutes = random.choice([0, 15, 30, 45])  # Quarter-hour intervals
    random_date = today + timedelta(days=random_days)
    return datetime(random_date.year, random_date.month, random_date.day, random_hours, random_minutes)

# Load data from Excel and add random date and time
@st.cache_data
def load_campaign_data(file_path):
    try:
        # Load the Excel file
        df = pd.read_csv(file_path)
        
        # Add random date and time
        df["Date & Time"] = [generate_random_datetime() for _ in range(len(df))]
        
        return df
    except Exception as e:
        st.error(f"Error loading campaign data: {e}")
        return pd.DataFrame()


class ResNetCustomModel(nn.Module):
    def __init__(self, num_classes=3):
        super(ResNetCustomModel, self).__init__()
        
        # Load pretrained ResNet-50 model
        self.resnet = models.resnet50(pretrained=True)
        
        # Freeze the pretrained layers (optional)
        for param in self.resnet.parameters():
            param.requires_grad = False
        
        # Replace the final fully connected layer with custom layers
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)

# Load your model with the custom architecture
@st.cache_resource
def load_model():
    model = ResNetCustomModel(num_classes=3)  # 3 classes: Normal, Benign, Malignant
    model.load_state_dict(torch.load("resnet_custom_model.pth", map_location=torch.device('cpu')))
    model.eval()  # Set to evaluation mode
    return model

# Preprocessing function for the image
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # Resize to model input size
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # Normalize as per your model’s requirements
    ])
    return transform(image).unsqueeze(0)  # Add batch dimension

# Prediction function
def predict(image, model):
    class_names = ["Benign", "Malignant", "Normal"]
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
        return class_names[predicted.item()]
    
def signup(json_file_path="data.json"):
    st.title("Signup Page")
    with st.form("signup_form"):
        st.write("Fill in the details below to create an account:")
        name = st.text_input("Name:")
        email = st.text_input("Email:")
        age = st.number_input("Age:", min_value=0, max_value=120)
        sex = st.radio("Sex:", ("Male", "Female", "Other"))
        password = st.text_input("Password:", type="password")
        confirm_password = st.text_input("Confirm Password:", type="password")
        if st.form_submit_button("Signup"):
            if password == confirm_password:
                user = create_account(
                    name,
                    email,
                    age,
                    sex,
                    password,
                    json_file_path,
                )
                session_state["logged_in"] = True
                session_state["user_info"] = user
            else:
                st.error("Passwords do not match. Please try again.")


def check_login(username, password, json_file_path="data.json"):
    try:
        with open(json_file_path, "r") as json_file:
            data = json.load(json_file)

        for user in data["users"]:
            if user["email"] == username and user["password"] == password:
                session_state["logged_in"] = True
                session_state["user_info"] = user
                st.success("Login successful!")
                return user
        return None
    except Exception as e:
        st.error(f"Error checking login: {e}")
        return None


def initialize_database(json_file_path="data.json"):
    try:
        # Check if JSON file exists
        if not os.path.exists(json_file_path):
            # Create an empty JSON structure
            data = {"users": []}
            with open(json_file_path, "w") as json_file:
                json.dump(data, json_file)
    except Exception as e:
        print(f"Error initializing database: {e}")


def create_account(name,email,age,sex,password,json_file_path="data.json"):
    try:
        # Check if the JSON file exists or is empty
        if not os.path.exists(json_file_path) or os.stat(json_file_path).st_size == 0:
            data = {"users": []}
        else:
            with open(json_file_path, "r") as json_file:
                data = json.load(json_file)

        # Append new user data to the JSON structure
        user_info = {
            "name": name,
            "email": email,
            "age": age,
            "sex": sex,
            "password": password,
        }
        data["users"].append(user_info)

        # Save the updated data to JSON
        with open(json_file_path, "w") as json_file:
            json.dump(data, json_file, indent=4)

        st.success("Account created successfully! You can now login.")
        return user_info
    except json.JSONDecodeError as e:
        st.error(f"Error decoding JSON: {e}")
        return None
    except Exception as e:
        st.error(f"Error creating account: {e}")
        return None


def login(json_file_path="data.json"):
    st.title("Login Page")
    username = st.text_input("Username:")
    password = st.text_input("Password:", type="password")

    login_button = st.button("Login")

    if login_button:
        user = check_login(username, password, json_file_path)
        if user is not None:
            session_state["logged_in"] = True
            session_state["user_info"] = user
        else:
            st.error("Invalid credentials. Please try again.")


def get_user_info(email, json_file_path="data.json"):
    try:
        with open(json_file_path, "r") as json_file:
            data = json.load(json_file)
            for user in data["users"]:
                if user["email"] == email:
                    return user
        return None
    except Exception as e:
        st.error(f"Error getting user information: {e}")
        return None


def render_dashboard(user_info, json_file_path="data.json"):
    try:
        st.title(f"Welcome to the Dashboard, {user_info['name']}!")
        st.subheader("User Information:")
        st.write(f"Name: {user_info['name']}")
        st.write(f"Sex: {user_info['sex']}")
        st.write(f"Age: {user_info['age']}")
    except Exception as e:
        st.error(f"Error rendering dashboard: {e}")


def main(json_file_path="data.json", therapists="therapists.json"):
    st.sidebar.title("Breast Cancer Detection App!!!")
    page = st.sidebar.radio(
        "Go to",
        (
            "Signup/Login",
            "Dashboard",
            "Campaigns",
            "Breast Cancer Detection"
        ),
        key="Cancer Detection",
    )

    if page == "Signup/Login":
        st.title("Signup/Login Page")
        login_or_signup = st.radio(
            "Select an option", ("Login", "Signup"), key="login_signup"
        )
        if login_or_signup == "Login":
            login(json_file_path)
        else:
            signup(json_file_path)

    elif page == "Dashboard":
        if session_state.get("logged_in"):
            render_dashboard(session_state["user_info"])
        else:
            st.warning("Please login/signup to view the dashboard.")
    elif page=='Campaigns':
        if session_state.get("logged_in"):
            # Load campaign data from Excel
            file_path = "Breast_Cancer_Awareness_Campaigns_Data__Complete_Address_.csv"  # Replace with your actual file path
            campaign_data = load_campaign_data(file_path)

            if campaign_data.empty:
                st.error("No campaign data available.")
                return

            # Detect user location
            if "selected_location" not in st.session_state:
                st.session_state["selected_location"] = st.session_state.get("user_location", "Unknown Location")

            # Filter campaigns based on location
            filtered_campaigns = campaign_data[campaign_data["City"] == st.session_state["selected_location"]]

            # Allow user to select another city
            city_input = st.selectbox(
                "Select a city for campaigns:",
                campaign_data["City"].unique(),
                index=campaign_data["City"].unique().tolist().index(st.session_state["selected_location"])
                if st.session_state["selected_location"] in campaign_data["City"].unique() else 0
            )

            if city_input != st.session_state["selected_location"]:
                st.session_state["selected_location"] = city_input

            # Update filtered campaigns
            filtered_campaigns = campaign_data[campaign_data["City"] == st.session_state["selected_location"]]

            # Display campaigns
            st.subheader(f"Campaigns in {st.session_state['selected_location']}:")
            if filtered_campaigns.empty:
                st.warning(f"No campaigns available in {st.session_state['selected_location']}.")
            else:
                for _, campaign in filtered_campaigns.iterrows():
                    st.write(f"**{campaign['Campaign Name']}**")
                    st.write(f"📍 Address: {campaign['Address']}")
                    st.write(f"📅 Date & Time: {campaign['Date & Time'].strftime('%A, %d %b %Y, %I:%M %p')}")
                    st.write(campaign["Description"])
                    st.markdown("---")
        else:
            st.warning("Please login/signup to view the dashboard.")
    elif page == "Breast Cancer Detection":
        if session_state.get("logged_in"):
            model = load_model()
            user_email = session_state["user_info"]["email"]
            # Streamlit layout
            st.title("Breast Cancer Image Classification")
            st.write("Upload an image to classify it as Normal, Benign, or Malignant.")

            # Image uploader
            uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                
                # Display the uploaded image
                st.image(image, caption='Uploaded Image')
                
                # Preprocess and predict
                st.write("Classifying...")
                image_tensor = preprocess_image(image)
                prediction = predict(image_tensor, model)
                
                # Display the prediction
                st.write(f"Prediction: **{prediction}**")

                if prediction == "Malignant":
                    st.error("⚠️ This case requires immediate attention.")
                elif prediction == "Benign":
                    st.warning("🔍 This case should be monitored.")
                else:
                    st.success("✔️ No immediate concern detected.")

                send_email(user_email, prediction)
        
        else:
            st.warning("Please login/signup to view the dashboard.")

if __name__ == "__main__":
    initialize_database()
    main()
