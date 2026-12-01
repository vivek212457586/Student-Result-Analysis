# Student Result Analysis Dashboard

## Hinglish Setup Guide

### 1. Python install karein
Python 3.10 ya newer install karein. Installation ke time "Add Python to PATH" select karein.

### 2. Project folder open karein
VS Code mein `Student_Result_Analysis` folder open karein.

### 3. Terminal mein dependencies install karein
```bash
pip install -r requirements.txt
```

### 4. App run karein
```bash
streamlit run app.py
```
Browser mein dashboard open ho jayega.

## CSV format
Apni CSV file mein ye columns hone chahiye:
- `name`
- `study_hours`
- `attendance`
- `math`
- `science`
- `english`

`student_id` optional hai. Marks aur attendance 0–100 ke beech hone chahiye. Study hours 0–24 ke beech hone chahiye.

## Features
- KPI cards: total students, average marks, highest marks, pass percentage
- Subject-wise average chart
- Pass/fail pie chart
- Marks distribution histogram
- Study hours vs marks scatter chart
- Student search and CSV download
- Linear Regression model for estimated marks

## Important
Sample data sirf demonstration ke liye hai. ML prediction estimate hai, guaranteed result nahi.
