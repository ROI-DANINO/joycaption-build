import runpod
import torch
from PIL import Image
from io import BytesIO
import base64
from transformers import AutoProcessor, LlavaForConditionalGeneration

# שימוש במודל JoyCaption הספציפי
# (הערה: JoyCaption לרוב עובד כ-adapter מעל מודל שפה, כאן נשתמש במימוש שתואם ל-Transformers)
MODEL_ID = "cgriffith/JoyCaption-Alpha-Two-Llama-3.1-8B"

model = None
processor = None
device = "cuda" if torch.cuda.is_available() else "cpu"

def init_model():
    global model, processor
    print(f"Loading JoyCaption Model: {MODEL_ID}...")
    
    # טעינת המודל ב-4bit כדי לחסוך זיכרון ולרוץ מהר ב-Serverless
    # אם נתקל בבעיות ב-Serverless נשנה את זה, אבל זה הסטנדרט כרגע
    try:
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        model = LlavaForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            device_map=device,
            trust_remote_code=True
        )
        print("Model Loaded Successfully!")
    except Exception as e:
        print(f"FATAL ERROR loading model: {e}")
        raise e

def decode_base64_image(image_string):
    base64_image = base64.b64decode(image_string)
    buffer = BytesIO(base64_image)
    image = Image.open(buffer).convert("RGB")
    return image

def handler(job):
    global model, processor
    
    if model is None:
        init_model()
        
    job_input = job["input"]
    image_base64 = job_input.get("image")
    # פרומפט ברירת מחדל שמותאם ל-JoyCaption
    prompt_text = job_input.get("prompt", "A descriptive caption for this image:") 
    
    if not image_base64:
        return {"error": "No image provided"}

    try:
        raw_image = decode_base64_image(image_base64)
        
        # הכנת הקלט למודל
        inputs = processor(text=prompt_text, images=raw_image, return_tensors="pt").to(device)
        
        # הרצת המודל
        with torch.inference_mode():
            generate_ids = model.generate(
                **inputs, 
                max_new_tokens=300, 
                do_sample=True, 
                temperature=0.6,
                top_p=0.9
            )
            
        output_text = processor.batch_decode(generate_ids, skip_special_tokens=True)[0]
        
        # ניקוי קטן לטקסט אם צריך (לפעמים המודל חוזר על הפרומפט)
        final_caption = output_text.replace(prompt_text, "").strip()
        
        return {"caption": final_caption}
        
    except Exception as e:
        return {"error": str(e)}

runpod.serverless.start({"handler": handler})
