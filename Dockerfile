# תשתית בסיסית עם CUDA ו-Python
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# הגדרת תיקיית עבודה
WORKDIR /app

# התקנת כלי מערכת נחוצים
RUN apt-get update && apt-get install -y git wget && rm -rf /var/lib/apt/lists/*

# העתקת קובץ התלויות והתקנה
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# שכפול המאגר של JoyCaption (כפי שביקשת)
RUN git clone https://github.com/fpgaminer/joycaption.git

# כאן אנחנו יכולים להוסיף סקריפט להורדת המשקולות מראש (Caching)
# זה קריטי כדי שלא תחכה 5 דקות בכל פעם שהשרת עולה
# (נשאיר את זה כרגע פשוט, אבל נשפר את זה בשלב הבא אם תרצה)

# העתקת ה-Handler שלנו
COPY handler.py .

# הפקודה שתרוץ כשהשרת עולה
CMD [ "python", "-u", "handler.py" ]
