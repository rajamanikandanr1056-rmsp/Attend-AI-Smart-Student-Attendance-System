# AI-Based Student Attendance System with Face Recognition and Eye-Blink Detection

An academic project for automated student attendance using Computer Vision (OpenCV & MediaPipe), Flask web backend, and SQLite database.

## Project Structure

```
student-attendance-system/
├── app.py
├── requirements.txt
├── README.md
├── database/
│   └── schema.sql
├── data/
│   └── students/
├── services/
├── templates/
│   └── index.html
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── main.js
```

## Setup & Running

1. **Navigate to directory:**
   ```cmd
   cd student-attendance-system
   ```

2. **Create Virtual Environment:**
   ```cmd
   python -m venv venv
   ```

3. **Activate Virtual Environment:**
   - **Command Prompt (cmd):** `venv\Scripts\activate`
   - **PowerShell:** `.\venv\Scripts\Activate.ps1`

4. **Install Dependencies:**
   ```cmd
   pip install -r requirements.txt
   ```

5. **Run Application:**
   ```cmd
   python app.py
   ```

