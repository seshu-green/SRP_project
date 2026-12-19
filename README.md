

## Overview

An intelligent, multimodal food and health assistant designed to connect everyday meals with reliable nutritional and medical insights. Built on a scalable Django backend with real-time Server-Sent Events (SSE), the application allows users to upload meal photos or ask questions in plain language—automatically identifying dishes through a vision recognition pipeline, cross-referencing nutritional values, preparation methods, and health records from the database, and streaming context-aware guidance live with clear step-by-step progress updates. Whether identifying a dish on a plate, comparing nutritional benefits, or checking which foods to eat or avoid for specific health conditions, it delivers fast, well-structured answers with full conversation history in a clean chat interface.
There are few layers developed before reaching core like guessing and like searching or querying or like filtering and then main core to ans.
---

## How to Use

### 1. Sign In or Create an Account

1. Open the login page in your browser.
2. Enter your email address and password.
3. If you are a new user, an account is created automatically on first sign-in and you are taken directly to the home dashboard.

### 2. Ask a Question by Text

1. Navigate to the **Chat** page.
2. Type a food, nutrition, recipe, or health-related question into the message box—for example:
* *"What are the health benefits and nutrients of ragi dosa?"*
* *"Which foods should I avoid if I have jaundice?"*
* *"Compare idli and upma for breakfast."*


3. Press **Send** and watch the live progress steps as the system searches health and food records, shortlists the most relevant matches, and streams the final answer token by token.

### 3. Identify Food from a Photo

1. In the **Chat** interface, click the image upload button and select one or more food photos from your device (optionally add a text question alongside the photo).
2. Submit the message—the vision pipeline scans the image and presents the top matching dish candidates.
3. Reply with the exact dish name or pick one of the suggested options to pull its full nutritional profile, preparation method, and health guidance.

### 4. Browse Food & Health Directories

* **Foods Directory:** Open the **Foods** tab to browse available dishes, variants, nutritional breakdowns, health benefits, and dish photos with smooth paginated loading.
* **Health Directory:** Open the **Health** tab to explore medical conditions, symptoms, general guidance, and specific foods to avoid.

### 5. Manage Your Chat History

* Every conversation turn—including image prompts and streamed replies—is saved automatically to your account so you can revisit past answers anytime.
* Use the **Clear / Flush** option when you want to wipe your saved conversation history and start fresh.

---

## Local Setup & Running the Services

1. **Install Dependencies**
```bash
pip install -r requirements.txt

```


2. **Apply Database Migrations**
```bash
python manage.py migrate

```


3. **Start the Microservices & Django Server**
* Start the vision recognition service on `[http://127.0.0.1:8002/predict_food](http://127.0.0.1:8002/predict_food)`
* Start the chat generation service on `[http://127.0.0.1:8003/chat](http://127.0.0.1:8003/chat)`
* Run the Django web server:
```bash
python manage.py runserver

```




4. Open `[http://127.0.0.1:8000/](http://127.0.0.1:8000/)` in your browser to start using the app.
